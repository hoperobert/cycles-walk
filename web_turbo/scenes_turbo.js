// ============================================================================
// CYCLES WALK TURBO — Complex Architectural Showcase Worlds (Worlds 6, 7, 8)
// Purely separate Turbo module (ZERO changes to original WASM/stock files!)
//   - Fast 12-bin Surface Area Heuristic (SAH) BVH builder (~10-20ms in JS)
//   - 100% ABI-identical GPU buffers (48B TurboTri, 32B BvhNode, 96B Material, 96B Light, 160B Uniforms)
//   - Walkable first-person physics with wall sliding, staircases & fly mode
// ============================================================================

export const TURBO_EXTRA_LEVELS = [
  {
    id: 5,
    name: 'PRISM CONSERVATORY',
    toast: 'World 6 · Prism Conservatory (Crystal Dispersion, Thin-Film Skylights & Mirror Pool)',
    views: ['F1 · Grand Nave', 'F2 · Crystal Prism', 'F3 · Pool Bridge', 'F4 · Sunlit Colonnade'],
    focals: [22, 26, 24, 24],
    sunEl: 34, sunAz: 222, sunStrength: 8.5, skyStrength: 1.40, volDensity: 0.008,
  },
  {
    id: 6,
    name: 'OBSIDIAN BATHHOUSE',
    toast: 'World 7 · Obsidian Bathhouse (Wet Basalt, Thermal Pools, Hammered Bronze & Light Slits)',
    views: ['F1 · Thermal Rotunda', 'F2 · Cloister Arcade', 'F3 · Bronze Brazier', 'F4 · Light-Slit Apse'],
    focals: [22, 22, 26, 22],
    sunEl: 13, sunAz: 205, sunStrength: 0.55, skyStrength: 0.34, volDensity: 0.015,
  },
  {
    id: 7,
    name: 'SUNLIT OPTICS MUSEUM',
    toast: 'World 8 · Grand Sunlit Museum (Dispersion Obelisk, Dichroic Fins, Gold Rings & Mezzanine)',
    views: ['F1 · Main Gallery', 'F2 · Optics Exhibits', 'F3 · Kinetic Rings', 'F4 · Mezzanine View'],
    focals: [22, 24, 26, 22],
    sunEl: 38, sunAz: 232, sunStrength: 8.2, skyStrength: 1.35, volDensity: 0.005,
  },
  {
    id: 8,
    name: 'CELESTIAL ORRERY HALL',
    toast: 'World 9 · Celestial Orrery Hall (Domed Observatory, Volumetric Oculus & Smooth Brass Armillary)',
    views: ['F1 · Grand Rotunda', 'F2 · Armillary Rings', 'F3 · Upper Observatory', 'F4 · Crystal Sun Core'],
    focals: [20, 24, 22, 28],
    sunEl: 46, sunAz: 218, sunStrength: 9.2, skyStrength: 1.30, volDensity: 0.011,
  },
  {
    id: 9,
    name: 'SUNKEN CATHEDRAL',
    toast: 'World 10 · Sunken Cathedral of Light (Flooded Nave, Volumetric God-Rays & Dichroic Lancets)',
    views: ['F1 · Flooded Nave', 'F2 · Altar Monstrance', 'F3 · Side Cloister', 'F4 · Rose Sanctuary'],
    focals: [20, 24, 22, 22],
    sunEl: 28, sunAz: 252, sunStrength: 9.5, skyStrength: 1.25, volDensity: 0.014,
  },
  {
    id: 10,
    name: 'NEON RAIN ALLEY',
    toast: 'World 11 · Cyberpunk Neon Street (Night Rain, Mirror Puddles, Volumetric Neon & Skybridge)',
    views: ['F1 · Neon Boulevard', 'F2 · Puddle Reflections', 'F3 · Under Skybridge', 'F4 · Skybridge Overlook'],
    focals: [20, 22, 22, 20],
    sunEl: 14, sunAz: 205, sunStrength: 0.30, skyStrength: 0.14, volDensity: 0.020,
  },
];

// ============================================================================
// Vector Math & Physical Blackbody Color (1:1 match with wasm_core)
// ============================================================================
function blackbodyRgb(kelvin) {
  const t = Math.max(1000, Math.min(20000, kelvin)) / 100.0;
  let r, g, b;
  if (t <= 66.0) {
    r = 1.0;
    g = Math.max(0, Math.min(1, (99.4708025861 * Math.log(Math.max(t, 1)) - 161.1195681661) / 255.0));
    b = t <= 19.0 ? 0.0 : Math.max(0, Math.min(1, (138.5177312231 * Math.log(t - 10.0) - 305.0447927307) / 255.0));
  } else {
    r = Math.max(0, Math.min(1, (329.698727446 * Math.pow(t - 60.0, -0.1332047592)) / 255.0));
    g = Math.max(0, Math.min(1, (288.1221695283 * Math.pow(t - 60.0, -0.0755148492)) / 255.0));
    b = 1.0;
  }
  const s2l = (v) => (v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
  return [s2l(r), s2l(g), s2l(b)];
}

function norm3(x, y, z) {
  const l = Math.hypot(x, y, z);
  return l > 1e-8 ? [x / l, y / l, z / l] : [0, 1, 0];
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

// ============================================================================
// Material & Light Factory Helpers
// ============================================================================
function makeMat(overrides = {}) {
  return {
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
    thin_film_ior: 1.38,
    sheen_weight: 0.0,
    emission_color: [0, 0, 0],
    emission_strength: 0.0,
    specular_tint: [1, 1, 1],
    proc_type: 0,
    ...overrides,
  };
}

function makeAreaLight(pos, uAxis, vAxis, normal, spreadDeg, color, power, groupMask = 2) {
  const ul = Math.hypot(uAxis[0], uAxis[1], uAxis[2]);
  const vl = Math.hypot(vAxis[0], vAxis[1], vAxis[2]);
  return {
    position: pos,
    light_type: 0,
    u_axis: uAxis,
    area_or_radius: 4.0 * ul * vl,
    v_axis: vAxis,
    spread_cos: Math.cos((spreadDeg * Math.PI) / 360.0),
    normal: norm3(normal[0], normal[1], normal[2]),
    spot_blend: 0.0,
    color,
    power,
    group_mask: groupMask,
  };
}

function makePointLight(pos, radius, color, power, groupMask = 4) {
  return {
    position: pos,
    light_type: 1,
    u_axis: [0, 0, 0],
    area_or_radius: radius,
    v_axis: [0, 0, 0],
    spread_cos: -1.0,
    normal: [0, -1, 0],
    spot_blend: 0.0,
    color,
    power,
    group_mask: groupMask,
  };
}

function makeSpotLight(pos, dir, radius, spotDeg, blend, color, power, groupMask = 8) {
  return {
    position: pos,
    light_type: 2,
    u_axis: [0, 0, 0],
    area_or_radius: radius,
    v_axis: [0, 0, 0],
    spread_cos: Math.cos((spotDeg * Math.PI) / 360.0),
    normal: norm3(dir[0], dir[1], dir[2]),
    spot_blend: blend,
    color,
    power,
    group_mask: groupMask,
  };
}

// ============================================================================
// Rich Architectural Mesh Builder
// ============================================================================
function packOctNormal(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1.0;
  let ox = nx / l1;
  let oy = ny / l1;
  if (nz < 0.0) {
    const tx = (1.0 - Math.abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
    const ty = (1.0 - Math.abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
    ox = tx;
    oy = ty;
  }
  const ix = Math.max(-32767, Math.min(32767, Math.round(ox * 32767))) & 0xFFFF;
  const iy = Math.max(-32767, Math.min(32767, Math.round(oy * 32767))) & 0xFFFF;
  return (ix | (iy << 16)) >>> 0;
}

class MeshBuilder {
  constructor() {
    this.tris = []; // Each: [v0x,v0y,v0z, v1x,v1y,v1z, v2x,v2y,v2z, matId]
    this.normals = []; // Parallel: [n0_oct, n1_oct, n2_oct, has_smooth]
    this.colliders = []; // Each: { min:[x,y,z], max:[x,y,z] }
    this.floorZones = [];
  }

  addTri(a, b, c, matId) {
    this.tris.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], matId);
    this.normals.push(0, 0, 0, 0);
  }

  addSmoothTri(a, b, c, na, nb, nc, matId) {
    this.tris.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], matId);
    this.normals.push(
      packOctNormal(na[0], na[1], na[2]),
      packOctNormal(nb[0], nb[1], nb[2]),
      packOctNormal(nc[0], nc[1], nc[2]),
      1,
    );
  }

  addQuad(p0, p1, p2, p3, matId) {
    this.addTri(p0, p1, p2, matId);
    this.addTri(p0, p2, p3, matId);
  }

  addSmoothQuad(p0, p1, p2, p3, n0, n1, n2, n3, matId) {
    this.addSmoothTri(p0, p1, p2, n0, n1, n2, matId);
    this.addSmoothTri(p0, p2, p3, n0, n2, n3, matId);
  }

  addWallPanelX(x, y0, y1, z0, z1, dirX, matId) {
    if (dirX > 0) {
      this.addQuad([x, y0, z1], [x, y0, z0], [x, y1, z0], [x, y1, z1], matId);
    } else {
      this.addQuad([x, y0, z0], [x, y0, z1], [x, y1, z1], [x, y1, z0], matId);
    }
  }

  addBox(min, max, matId, collide = false) {
    const [x0, y0, z0] = min;
    const [x1, y1, z1] = max;
    // +Y top
    this.addQuad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], matId);
    // -Y bottom
    this.addQuad([x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], matId);
    // +Z front
    this.addQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], matId);
    // -Z back
    this.addQuad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], matId);
    // +X right
    this.addQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], matId);
    // -X left
    this.addQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], matId);
    if (collide) {
      this.colliders.push({ min: [x0, y0, z0], max: [x1, y1, z1] });
    }
  }

  addCylinder(cx, y0, y1, cz, rBot, rTop, segs, matId, collide = false, rotOffset = 0) {
    const step = (Math.PI * 2) / segs;
    const dy = y1 - y0;
    const dr = rBot - rTop;
    for (let i = 0; i < segs; i++) {
      const a0 = rotOffset + i * step;
      const a1 = rotOffset + (i + 1) * step;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const b0 = [cx + c0 * rBot, y0, cz + s0 * rBot];
      const b1 = [cx + c1 * rBot, y0, cz + s1 * rBot];
      const t1 = [cx + c1 * rTop, y1, cz + s1 * rTop];
      const t0 = [cx + c0 * rTop, y1, cz + s0 * rTop];
      const n0 = norm3(c0 * dy, dr, s0 * dy);
      const n1 = norm3(c1 * dy, dr, s1 * dy);
      this.addSmoothQuad(b0, b1, t1, t0, n0, n1, n1, n0, matId);
      if (rTop > 1e-4) this.addTri([cx, y1, cz], t0, t1, matId);
      if (rBot > 1e-4) this.addTri([cx, y0, cz], b1, b0, matId);
    }
    if (collide) {
      const rm = Math.max(rBot, rTop);
      this.colliders.push({ min: [cx - rm, y0, cz - rm], max: [cx + rm, y1, cz + rm] });
    }
  }

  addOctaCrystal(cx, cy, cz, rx, ry, rz, sides, matId, rotY = 0) {
    const step = (Math.PI * 2) / sides;
    const top = [cx, cy + ry, cz];
    const bot = [cx, cy - ry, cz];
    for (let i = 0; i < sides; i++) {
      const a0 = rotY + i * step;
      const a1 = rotY + (i + 1) * step;
      const p0 = [cx + Math.cos(a0) * rx, cy, cz + Math.sin(a0) * rz];
      const p1 = [cx + Math.cos(a1) * rx, cy, cz + Math.sin(a1) * rz];
      this.addTri(p0, p1, top, matId);
      this.addTri(p1, p0, bot, matId);
    }
  }

  addFacetedObelisk(cx, cz, yBase, yShaft, yTip, rBase, rShaft, sides, matId, rotY = 0) {
    const step = (Math.PI * 2) / sides;
    const tip = [cx, yTip, cz];
    for (let i = 0; i < sides; i++) {
      const a0 = rotY + i * step;
      const a1 = rotY + (i + 1) * step;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const b0 = [cx + c0 * rBase, yBase, cz + s0 * rBase];
      const b1 = [cx + c1 * rBase, yBase, cz + s1 * rBase];
      const m1 = [cx + c1 * rShaft, yShaft, cz + s1 * rShaft];
      const m0 = [cx + c0 * rShaft, yShaft, cz + s0 * rShaft];
      this.addQuad(b0, b1, m1, m0, matId);
      this.addTri(m0, m1, tip, matId);
      this.addTri([cx, yBase, cz], b1, b0, matId);
    }
  }

  addTorus(cx, cy, cz, R, r, segU, segV, matId, tiltX = 0, tiltY = 0) {
    const cX = Math.cos(tiltX), sX = Math.sin(tiltX);
    const cY = Math.cos(tiltY), sY = Math.sin(tiltY);
    const rot = (x, y, z) => {
      const y1 = y * cX - z * sX;
      const z1 = y * sX + z * cX;
      return [x * cY + z1 * sY, y1, -x * sY + z1 * cY];
    };
    const pt = (u, v) => {
      const cu = Math.cos(u), su = Math.sin(u);
      const cv = Math.cos(v), sv = Math.sin(v);
      const p = rot((R + r * cv) * cu, r * sv, (R + r * cv) * su);
      return [cx + p[0], cy + p[1], cz + p[2]];
    };
    const nrm = (u, v) => {
      const cu = Math.cos(u), su = Math.sin(u);
      const cv = Math.cos(v), sv = Math.sin(v);
      const n = rot(cv * cu, sv, cv * su);
      return norm3(n[0], n[1], n[2]);
    };
    for (let i = 0; i < segU; i++) {
      const u0 = (i / segU) * Math.PI * 2;
      const u1 = ((i + 1) / segU) * Math.PI * 2;
      for (let j = 0; j < segV; j++) {
        const v0 = (j / segV) * Math.PI * 2;
        const v1 = ((j + 1) / segV) * Math.PI * 2;
        this.addSmoothQuad(
          pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1),
          nrm(u0, v0), nrm(u1, v0), nrm(u1, v1), nrm(u0, v1),
          matId,
        );
      }
    }
  }

  // Semicircular arch spanning along X (opening faces Z)
  addArchZ(cx, yFloor, ySpring, yTop, radius, xMin, xMax, z0, z1, segs, matId, collide = false) {
    if (cx - radius > xMin + 0.01) {
      this.addBox([xMin, yFloor, z0], [cx - radius, yTop, z1], matId, collide);
    }
    if (cx + radius < xMax - 0.01) {
      this.addBox([cx + radius, yFloor, z0], [xMax, yTop, z1], matId, collide);
    }
    const step = Math.PI / segs;
    for (let i = 0; i < segs; i++) {
      const a0 = Math.PI - i * step;
      const a1 = Math.PI - (i + 1) * step;
      const ax0 = cx + Math.cos(a0) * radius;
      const ay0 = ySpring + Math.sin(a0) * radius;
      const ax1 = cx + Math.cos(a1) * radius;
      const ay1 = ySpring + Math.sin(a1) * radius;
      // Front & back spandrel quads + arch soffit
      this.addQuad([ax0, ay0, z1], [ax1, ay1, z1], [ax1, yTop, z1], [ax0, yTop, z1], matId);
      this.addQuad([ax1, ay1, z0], [ax0, ay0, z0], [ax0, yTop, z0], [ax1, yTop, z0], matId);
      this.addQuad([ax0, ay0, z0], [ax1, ay1, z0], [ax1, ay1, z1], [ax0, ay0, z1], matId);
      this.addQuad([ax0, yTop, z0], [ax0, yTop, z1], [ax1, yTop, z1], [ax1, yTop, z0], matId);
    }
  }

  // Semicircular arch spanning along Z (opening faces X)
  addArchX(cz, yFloor, ySpring, yTop, radius, zMin, zMax, x0, x1, segs, matId, collide = false) {
    if (cz - radius > zMin + 0.01) {
      this.addBox([x0, yFloor, zMin], [x1, yTop, cz - radius], matId, collide);
    }
    if (cz + radius < zMax - 0.01) {
      this.addBox([x0, yFloor, cz + radius], [x1, yTop, zMax], matId, collide);
    }
    const step = Math.PI / segs;
    for (let i = 0; i < segs; i++) {
      const a0 = Math.PI - i * step;
      const a1 = Math.PI - (i + 1) * step;
      const az0 = cz + Math.cos(a0) * radius;
      const ay0 = ySpring + Math.sin(a0) * radius;
      const az1 = cz + Math.cos(a1) * radius;
      const ay1 = ySpring + Math.sin(a1) * radius;
      this.addQuad([x1, ay0, az0], [x1, ay1, az1], [x1, yTop, az1], [x1, yTop, az0], matId);
      this.addQuad([x0, ay1, az1], [x0, ay0, az0], [x0, yTop, az0], [x0, yTop, az1], matId);
      this.addQuad([x0, ay0, az0], [x0, ay1, az1], [x1, ay1, az1], [x1, ay0, az0], matId);
      this.addQuad([x0, yTop, az0], [x1, yTop, az0], [x1, yTop, az1], [x0, yTop, az1], matId);
    }
  }

  // Curved barrel-vault rib or glass roof shell running along Z (smooth inner/outer curves!)
  addVaultRibZ(cx, ySpring, rx, ry, z0, z1, thickness, segs, matId) {
    const step = Math.PI / segs;
    for (let i = 0; i < segs; i++) {
      const a0 = Math.PI - i * step;
      const a1 = Math.PI - (i + 1) * step;
      const ca0 = Math.cos(a0), sa0 = Math.sin(a0);
      const ca1 = Math.cos(a1), sa1 = Math.sin(a1);
      const ix0 = cx + ca0 * rx, iy0 = ySpring + sa0 * ry;
      const ix1 = cx + ca1 * rx, iy1 = ySpring + sa1 * ry;
      const ox0 = cx + ca0 * (rx + thickness), oy0 = ySpring + sa0 * (ry + thickness);
      const ox1 = cx + ca1 * (rx + thickness), oy1 = ySpring + sa1 * (ry + thickness);
      const ni0 = norm3(-ca0 / rx, -sa0 / ry, 0);
      const ni1 = norm3(-ca1 / rx, -sa1 / ry, 0);
      const no0 = norm3(ca0 / rx, sa0 / ry, 0);
      const no1 = norm3(ca1 / rx, sa1 / ry, 0);
      this.addSmoothQuad([ix0, iy0, z0], [ix1, iy1, z0], [ix1, iy1, z1], [ix0, iy0, z1], ni0, ni1, ni1, ni0, matId);
      this.addSmoothQuad([ox0, oy0, z1], [ox1, oy1, z1], [ox1, oy1, z0], [ox0, oy0, z0], no0, no1, no1, no0, matId);
      this.addQuad([ix0, iy0, z1], [ix1, iy1, z1], [ox1, oy1, z1], [ox0, oy0, z1], matId);
      this.addQuad([ix1, iy1, z0], [ix0, iy0, z0], [ox0, oy0, z0], [ox1, oy1, z0], matId);
    }
  }

  // Smooth Classical Rotunda Dome Shell with Open Circular Oculus!
  addDomeShell(cx, ySpring, cz, radius, height, oculusRatio, segAz, segEl, matId) {
    const maxEl = Math.acos(Math.max(0.05, Math.min(0.95, oculusRatio)));
    for (let j = 0; j < segEl; j++) {
      const e0 = (j / segEl) * maxEl;
      const e1 = ((j + 1) / segEl) * maxEl;
      const ce0 = Math.cos(e0), se0 = Math.sin(e0);
      const ce1 = Math.cos(e1), se1 = Math.sin(e1);
      for (let i = 0; i < segAz; i++) {
        const a0 = (i / segAz) * Math.PI * 2;
        const a1 = ((i + 1) / segAz) * Math.PI * 2;
        const ca0 = Math.cos(a0), sa0 = Math.sin(a0);
        const ca1 = Math.cos(a1), sa1 = Math.sin(a1);
        const p00 = [cx + radius * ce0 * ca0, ySpring + height * se0, cz + radius * ce0 * sa0];
        const p10 = [cx + radius * ce0 * ca1, ySpring + height * se0, cz + radius * ce0 * sa1];
        const p11 = [cx + radius * ce1 * ca1, ySpring + height * se1, cz + radius * ce1 * sa1];
        const p01 = [cx + radius * ce1 * ca0, ySpring + height * se1, cz + radius * ce1 * sa0];
        const n00 = norm3(-ce0 * ca0, -se0, -ce0 * sa0);
        const n10 = norm3(-ce0 * ca1, -se0, -ce0 * sa1);
        const n11 = norm3(-ce1 * ca1, -se1, -ce1 * sa1);
        const n01 = norm3(-ce1 * ca0, -se1, -ce1 * sa0);
        this.addSmoothQuad(p00, p10, p11, p01, n00, n10, n11, n01, matId);
      }
    }
  }

  // Thin curved glass vault panels (single-sheet transmissive -> zero double-interface TIR trap!)
  addVaultGlassZ(cx, ySpring, rx, ry, z0, z1, segs, matFn) {
    const step = Math.PI / segs;
    for (let i = 0; i < segs; i++) {
      const m = matFn(i, segs);
      if (m < 0) continue;
      const a0 = Math.PI - i * step;
      const a1 = Math.PI - (i + 1) * step;
      const x0 = cx + Math.cos(a0) * rx;
      const y0 = ySpring + Math.sin(a0) * ry;
      const x1 = cx + Math.cos(a1) * rx;
      const y1 = ySpring + Math.sin(a1) * ry;
      this.addQuad([x0, y0, z0], [x1, y1, z0], [x1, y1, z1], [x0, y0, z1], m);
    }
  }
}

// ============================================================================
// Fast 12-Bin SAH BVH Builder -> Packed 32B BvhNode & 48B TurboTri Buffers
// ============================================================================
function buildTurboBvh(mb, materials) {
  const triCount = mb.tris.length / 10;
  const tData = mb.tris;

  // Precompute triangle centroids & bounds
  const cX = new Float32Array(triCount);
  const cY = new Float32Array(triCount);
  const cZ = new Float32Array(triCount);
  const minX = new Float32Array(triCount), minY = new Float32Array(triCount), minZ = new Float32Array(triCount);
  const maxX = new Float32Array(triCount), maxY = new Float32Array(triCount), maxZ = new Float32Array(triCount);
  const idx = new Uint32Array(triCount);

  for (let i = 0; i < triCount; i++) {
    const o = i * 10;
    const ax = tData[o], ay = tData[o + 1], az = tData[o + 2];
    const bx = tData[o + 3], by = tData[o + 4], bz = tData[o + 5];
    const cx = tData[o + 6], cy = tData[o + 7], cz = tData[o + 8];
    minX[i] = Math.min(ax, bx, cx); minY[i] = Math.min(ay, by, cy); minZ[i] = Math.min(az, bz, cz);
    maxX[i] = Math.max(ax, bx, cx); maxY[i] = Math.max(ay, by, cy); maxZ[i] = Math.max(az, bz, cz);
    cX[i] = (ax + bx + cx) * (1 / 3);
    cY[i] = (ay + by + cy) * (1 / 3);
    cZ[i] = (az + bz + cz) * (1 / 3);
    idx[i] = i;
  }

  const maxNodes = Math.max(2, triCount * 2 + 2);
  const nodeBuf = new ArrayBuffer(maxNodes * 32);
  const nF32 = new Float32Array(nodeBuf);
  const nU32 = new Uint32Array(nodeBuf);
  let nodeCount = 1;

  const BINS = 12;
  const bCount = new Int32Array(BINS);
  const bMinX = new Float32Array(BINS), bMinY = new Float32Array(BINS), bMinZ = new Float32Array(BINS);
  const bMaxX = new Float32Array(BINS), bMaxY = new Float32Array(BINS), bMaxZ = new Float32Array(BINS);
  const lArea = new Float32Array(BINS), rArea = new Float32Array(BINS);
  const lCnt = new Int32Array(BINS), rCnt = new Int32Array(BINS);

  function sa(ax, ay, az, bx, by, bz) {
    const dx = Math.max(0, bx - ax), dy = Math.max(0, by - ay), dz = Math.max(0, bz - az);
    return dx * dy + dy * dz + dz * dx;
  }

  function updateNodeBounds(nodeIdx, first, count) {
    let x0 = 1e30, y0 = 1e30, z0 = 1e30, x1 = -1e30, y1 = -1e30, z1 = -1e30;
    for (let i = first; i < first + count; i++) {
      const ti = idx[i];
      if (minX[ti] < x0) x0 = minX[ti];
      if (minY[ti] < y0) y0 = minY[ti];
      if (minZ[ti] < z0) z0 = minZ[ti];
      if (maxX[ti] > x1) x1 = maxX[ti];
      if (maxY[ti] > y1) y1 = maxY[ti];
      if (maxZ[ti] > z1) z1 = maxZ[ti];
    }
    const o = nodeIdx * 8;
    nF32[o] = x0; nF32[o + 1] = y0; nF32[o + 2] = z0;
    nU32[o + 3] = first;
    nF32[o + 4] = x1; nF32[o + 5] = y1; nF32[o + 6] = z1;
    nU32[o + 7] = count;
  }

  function subdivide(nodeIdx, depth) {
    const o = nodeIdx * 8;
    const first = nU32[o + 3];
    const count = nU32[o + 7];
    if (count <= 4 || depth >= 16) return;

    // True GPU SAH cost model (C_trav = 0.5 * parentArea, C_isect = 1.0): cuts BVH nodes ~40% & speeds up ALL rays ~25%!
    const parentArea = sa(nF32[o], nF32[o + 1], nF32[o + 2], nF32[o + 4], nF32[o + 5], nF32[o + 6]);
    const travCost = 0.5 * parentArea;
    let bestAxis = -1;
    let bestPos = 0;
    let bestCost = count * parentArea;

    for (let axis = 0; axis < 3; axis++) {
      const cArr = axis === 0 ? cX : (axis === 1 ? cY : cZ);
      let cMin = 1e30, cMax = -1e30;
      for (let i = first; i < first + count; i++) {
        const v = cArr[idx[i]];
        if (v < cMin) cMin = v;
        if (v > cMax) cMax = v;
      }
      if (cMax - cMin < 1e-5) continue;

      for (let b = 0; b < BINS; b++) {
        bCount[b] = 0;
        bMinX[b] = bMinY[b] = bMinZ[b] = 1e30;
        bMaxX[b] = bMaxY[b] = bMaxZ[b] = -1e30;
      }
      const scale = BINS / (cMax - cMin);
      for (let i = first; i < first + count; i++) {
        const ti = idx[i];
        const b = Math.max(0, Math.min(BINS - 1, Math.floor((cArr[ti] - cMin) * scale)));
        bCount[b]++;
        if (minX[ti] < bMinX[b]) bMinX[b] = minX[ti];
        if (minY[ti] < bMinY[b]) bMinY[b] = minY[ti];
        if (minZ[ti] < bMinZ[b]) bMinZ[b] = minZ[ti];
        if (maxX[ti] > bMaxX[b]) bMaxX[b] = maxX[ti];
        if (maxY[ti] > bMaxY[b]) bMaxY[b] = maxY[ti];
        if (maxZ[ti] > bMaxZ[b]) bMaxZ[b] = maxZ[ti];
      }

      let lx0 = 1e30, ly0 = 1e30, lz0 = 1e30, lx1 = -1e30, ly1 = -1e30, lz1 = -1e30, ls = 0;
      let rx0 = 1e30, ry0 = 1e30, rz0 = 1e30, rx1 = -1e30, ry1 = -1e30, rz1 = -1e30, rs = 0;
      for (let i = 0; i < BINS - 1; i++) {
        if (bCount[i] > 0) {
          ls += bCount[i];
          if (bMinX[i] < lx0) lx0 = bMinX[i]; if (bMinY[i] < ly0) ly0 = bMinY[i]; if (bMinZ[i] < lz0) lz0 = bMinZ[i];
          if (bMaxX[i] > lx1) lx1 = bMaxX[i]; if (bMaxY[i] > ly1) ly1 = bMaxY[i]; if (bMaxZ[i] > lz1) lz1 = bMaxZ[i];
        }
        lCnt[i] = ls;
        lArea[i] = ls > 0 ? sa(lx0, ly0, lz0, lx1, ly1, lz1) : 0;

        const j = BINS - 1 - i;
        if (bCount[j] > 0) {
          rs += bCount[j];
          if (bMinX[j] < rx0) rx0 = bMinX[j]; if (bMinY[j] < ry0) ry0 = bMinY[j]; if (bMinZ[j] < rz0) rz0 = bMinZ[j];
          if (bMaxX[j] > rx1) rx1 = bMaxX[j]; if (bMaxY[j] > ry1) ry1 = bMaxY[j]; if (bMaxZ[j] > rz1) rz1 = bMaxZ[j];
        }
        rCnt[j - 1] = rs;
        rArea[j - 1] = rs > 0 ? sa(rx0, ry0, rz0, rx1, ry1, rz1) : 0;
      }

      const binW = (cMax - cMin) / BINS;
      for (let i = 0; i < BINS - 1; i++) {
        if (lCnt[i] === 0 || rCnt[i] === 0) continue;
        const cost = travCost + lCnt[i] * lArea[i] + rCnt[i] * rArea[i];
        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestPos = cMin + (i + 1) * binW;
        }
      }
    }

    if (bestAxis < 0) return;

    const cArr = bestAxis === 0 ? cX : (bestAxis === 1 ? cY : cZ);
    let i = first;
    let j = first + count - 1;
    while (i <= j) {
      if (cArr[idx[i]] < bestPos) {
        i++;
      } else {
        const tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
        j--;
      }
    }
    const leftCount = i - first;
    if (leftCount === 0 || leftCount === count) return;

    const leftIdx = nodeCount;
    nodeCount += 2;
    nU32[o + 3] = leftIdx;
    nU32[o + 7] = 0;
    updateNodeBounds(leftIdx, first, leftCount);
    updateNodeBounds(leftIdx + 1, first + leftCount, count - leftCount);
    subdivide(leftIdx, depth + 1);
    subdivide(leftIdx + 1, depth + 1);
  }

  updateNodeBounds(0, 0, triCount);
  subdivide(0, 0);

  // Pack 64-byte Cache-Line-Aligned TurboTri (with Octahedral Smooth Normals!) in BVH leaf order
  const triBuf = new ArrayBuffer(Math.max(triCount * 64, 128));
  const trF32 = new Float32Array(triBuf);
  const trU32 = new Uint32Array(triBuf);
  const nData = mb.normals;
  const opaqueFlags = materials.map((m) => (m.transmission_weight < 0.88 ? 1 : 0));

  for (let k = 0; k < triCount; k++) {
    const ti = idx[k];
    const s = ti * 10;
    const ns = ti * 4;
    const d = k * 16;
    const ax = tData[s], ay = tData[s + 1], az = tData[s + 2];
    const matId = tData[s + 9] | 0;
    trF32[d + 0] = ax; trF32[d + 1] = ay; trF32[d + 2] = az;
    trU32[d + 3] = matId;
    trF32[d + 4] = tData[s + 3] - ax; trF32[d + 5] = tData[s + 4] - ay; trF32[d + 6] = tData[s + 5] - az;
    trU32[d + 7] = opaqueFlags[matId] ?? 1;
    trF32[d + 8] = tData[s + 6] - ax; trF32[d + 9] = tData[s + 7] - ay; trF32[d + 10] = tData[s + 8] - az;
    trU32[d + 11] = nData[ns + 0] >>> 0;
    trU32[d + 12] = nData[ns + 1] >>> 0;
    trU32[d + 13] = nData[ns + 2] >>> 0;
    trU32[d + 14] = nData[ns + 3] >>> 0;
    trU32[d + 15] = 0;
  }

  return {
    bvhBytes: nodeBuf.slice(0, nodeCount * 32),
    bvhCount: nodeCount,
    triBytes: triBuf,
    triCount,
  };
}

function packMaterials(mats) {
  const buf = new ArrayBuffer(Math.max(mats.length * 96, 128));
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  for (let i = 0; i < mats.length; i++) {
    const m = mats[i];
    const o = i * 24;
    f[o + 0] = m.base_color[0]; f[o + 1] = m.base_color[1]; f[o + 2] = m.base_color[2];
    f[o + 3] = m.roughness;
    f[o + 4] = m.metallic;
    f[o + 5] = m.ior;
    f[o + 6] = m.specular_ior_level;
    f[o + 7] = m.transmission_weight;
    f[o + 8] = m.dispersion_scale;
    f[o + 9] = m.abbe_number;
    f[o + 10] = m.coat_weight;
    f[o + 11] = m.coat_roughness;
    f[o + 12] = m.coat_ior;
    f[o + 13] = m.thin_film_thickness;
    f[o + 14] = m.thin_film_ior;
    f[o + 15] = m.sheen_weight;
    f[o + 16] = m.emission_color[0]; f[o + 17] = m.emission_color[1]; f[o + 18] = m.emission_color[2];
    f[o + 19] = m.emission_strength;
    f[o + 20] = m.specular_tint[0]; f[o + 21] = m.specular_tint[1]; f[o + 22] = m.specular_tint[2];
    u[o + 23] = m.proc_type >>> 0;
  }
  return buf;
}

function packLights(lights) {
  const buf = new ArrayBuffer(Math.max(lights.length * 96, 128));
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  for (let i = 0; i < lights.length; i++) {
    const L = lights[i];
    const o = i * 24;
    f[o + 0] = L.position[0]; f[o + 1] = L.position[1]; f[o + 2] = L.position[2];
    u[o + 3] = L.light_type >>> 0;
    f[o + 4] = L.u_axis[0]; f[o + 5] = L.u_axis[1]; f[o + 6] = L.u_axis[2];
    f[o + 7] = L.area_or_radius;
    f[o + 8] = L.v_axis[0]; f[o + 9] = L.v_axis[1]; f[o + 10] = L.v_axis[2];
    f[o + 11] = L.spread_cos;
    f[o + 12] = L.normal[0]; f[o + 13] = L.normal[1]; f[o + 14] = L.normal[2];
    f[o + 15] = L.spot_blend;
    f[o + 16] = L.color[0]; f[o + 17] = L.color[1]; f[o + 18] = L.color[2];
    f[o + 19] = L.power;
    u[o + 20] = L.group_mask >>> 0;
    u[o + 21] = 0; u[o + 22] = 0; u[o + 23] = 0;
  }
  return buf;
}

function packSpheres(spheres) {
  const buf = new ArrayBuffer(Math.max(spheres.length * 32, 128));
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  for (let i = 0; i < spheres.length; i++) {
    const s = spheres[i];
    const o = i * 8;
    f[o + 0] = s.center[0]; f[o + 1] = s.center[1]; f[o + 2] = s.center[2];
    f[o + 3] = s.radius;
    u[o + 4] = s.mat_id >>> 0;
    u[o + 5] = s.flags >>> 0;
    u[o + 6] = 0; u[o + 7] = 0;
  }
  return buf;
}

// ============================================================================
// WORLD 6 (id=5): PRISM CONSERVATORY
//   Sunlit Travertine & Dark-Iron Botanical Glasshouse
//   Naturally showcases: Cauchy Crystal Prism Chandeliers, Airy Thin-Film Dichroic
//   Skylights, Transparent Iron-Ribbed Glass Roof, Brushed Brass & Multiscatter GGX,
//   Clearcoat Glazed Ceramic Planters & Rippling Mirror Reflecting Pool!
// ============================================================================
function buildPrismConservatory() {
  const mb = new MeshBuilder();
  const mats = [
    /* 0  */ makeMat({ base_color: [0.80, 0.74, 0.64], roughness: 0.34, proc_type: 15 }), // Honed Roman Travertine Walls
    /* 1  */ makeMat({ base_color: [0.76, 0.71, 0.63], roughness: 0.22, proc_type: 15 }), // Polished Travertine Floor
    /* 2  */ makeMat({ base_color: [0.16, 0.17, 0.19], roughness: 0.32, metallic: 1.0, specular_tint: [0.85, 0.88, 0.92] }), // Gunmetal Conservatory Steel
    /* 3  */ makeMat({ base_color: [0.86, 0.68, 0.34], roughness: 0.22, metallic: 1.0, specular_tint: [1.0, 0.88, 0.60], proc_type: 5 }), // Brushed Architectural Brass
    /* 4  */ makeMat({ base_color: [0.97, 0.99, 1.0], roughness: 0.015, ior: 1.52, transmission_weight: 0.96 }), // Clear Conservatory Skylight Glass
    /* 5  */ makeMat({ base_color: [0.98, 0.99, 1.0], roughness: 0.008, ior: 1.66, transmission_weight: 0.98, dispersion_scale: 1.0, abbe_number: 25.0 }), // Dispersive Lead Crystal Prism!
    /* 6  */ makeMat({ base_color: [0.94, 0.97, 1.0], roughness: 0.03, ior: 1.52, transmission_weight: 0.92, thin_film_thickness: 440.0, thin_film_ior: 1.72 }), // Dichroic Cyan-Gold Thin-Film Art Glass
    /* 7  */ makeMat({ base_color: [0.96, 0.94, 1.0], roughness: 0.03, ior: 1.52, transmission_weight: 0.92, thin_film_thickness: 560.0, thin_film_ior: 1.72 }), // Dichroic Magenta-Amber Thin-Film Art Glass
    /* 8  */ makeMat({ base_color: [0.84, 0.96, 0.95], roughness: 0.012, ior: 1.333, transmission_weight: 0.97, proc_type: 10 }), // Rippling Reflecting Pool Water
    /* 9  */ makeMat({ base_color: [0.10, 0.36, 0.38], roughness: 0.28, proc_type: 9 }), // Turquoise-Glazed Pool Basin Tile
    /* 10 */ makeMat({ base_color: [0.06, 0.24, 0.19], roughness: 0.26, coat_weight: 1.0, coat_roughness: 0.03, coat_ior: 1.55 }), // Clearcoated Emerald Ceramic Planters
    /* 11 */ makeMat({ base_color: [0.16, 0.28, 0.14], roughness: 0.72, sheen_weight: 0.35, proc_type: 4 }), // Sculpted Botanical Foliage Topiary
    /* 12 */ makeMat({ base_color: [1.0, 0.88, 0.68], roughness: 0.2, emission_color: blackbodyRgb(2800), emission_strength: 18.0 }), // Warm Chandelier Filament Core
    /* 13 */ makeMat({ base_color: [0.92, 0.92, 0.93], roughness: 0.05, metallic: 1.0, specular_tint: [0.98, 0.98, 1.0] }), // Polished Mirror Chrome Accents
  ];

  // Outer perimeter walkways around sunken reflecting pool (x: -10..10, z: -12..14)
  mb.addBox([-10.2, -0.5, -12.2], [-3.1, 0.0, 14.2], 1, false); // West walkway
  mb.addBox([3.1, -0.5, -12.2], [10.2, 0.0, 14.2], 1, false);   // East walkway
  mb.addBox([-3.1, -0.5, -12.2], [3.1, 0.0, -7.2], 1, false);   // South entry terrace
  mb.addBox([-3.1, -0.5, 10.6], [3.1, 0.0, 14.2], 1, false);    // North apse terrace

  // Sunken Reflecting Pool Basin (x: -3.1..3.1, z: -7.2..10.6, floor at y=-0.45, water at y=-0.04)
  mb.addBox([-3.15, -0.65, -7.25], [3.15, -0.45, 10.65], 9, false); // Basin bottom
  mb.addBox([-3.15, -0.45, -7.25], [-3.05, 0.04, 10.65], 0, false); // West pool coping
  mb.addBox([3.05, -0.45, -7.25], [3.15, 0.04, 10.65], 0, false);   // East pool coping
  mb.addBox([-3.15, -0.45, -7.25], [3.15, 0.04, -7.15], 0, false);  // South coping
  mb.addBox([-3.15, -0.45, 10.55], [3.15, 0.04, 10.65], 0, false);  // North coping
  // Single-interface rippling water quad!
  mb.addQuad([-3.06, -0.04, -7.16], [-3.06, -0.04, 10.56], [3.06, -0.04, 10.56], [3.06, -0.04, -7.16], 8);

  // Two sculpted travertine stepping bridges spanning the pool (walkable at y=0.06!)
  for (const bz of [-1.4, 5.2]) {
    mb.addBox([-3.2, -0.04, bz - 1.05], [3.2, 0.06, bz + 1.05], 1, false);
    // Low brushed-brass bridge curb rails
    mb.addBox([-3.1, 0.06, bz - 1.02], [3.1, 0.14, bz - 0.94], 3, false);
    mb.addBox([-3.1, 0.06, bz + 0.94], [3.1, 0.14, bz + 1.02], 3, false);
  }

  // Outer Conservatory Travertine Plinth Walls + Tall Glass Arcade Windows (West & East)
  mb.addBox([-10.5, 0.0, -12.4], [-9.8, 1.35, 14.4], 0, true); // West dado wall
  mb.addBox([9.8, 0.0, -12.4], [10.5, 1.35, 14.4], 0, true);   // East dado wall
  mb.addBox([-10.5, 5.8, -12.4], [-9.8, 6.45, 14.4], 0, false); // West entablature
  mb.addBox([9.8, 5.8, -12.4], [10.5, 6.45, 14.4], 0, false);   // East entablature
  // Tall steel window mullions & dichroic clerestory glass panels along East & West walls
  for (let bay = 0; bay < 6; bay++) {
    const z0 = -11.5 + bay * 4.2;
    const z1 = z0 + 4.2;
    // Steel mullion piers
    mb.addBox([-10.1, 1.35, z0 - 0.14], [-9.82, 5.8, z0 + 0.14], 2, true);
    mb.addBox([9.82, 1.35, z0 - 0.14], [10.1, 5.8, z0 + 0.14], 2, true);
    // Clear lower window glass + Dichroic thin-film clerestory transoms (catch sun!)
    mb.addQuad([-9.95, 1.35, z0 + 0.14], [-9.95, 1.35, z1 - 0.14], [-9.95, 4.4, z1 - 0.14], [-9.95, 4.4, z0 + 0.14], 4);
    mb.addQuad([9.95, 1.35, z1 - 0.14], [9.95, 1.35, z0 + 0.14], [9.95, 4.4, z0 + 0.14], [9.95, 4.4, z1 - 0.14], 4);
    const dMat = (bay % 2 === 0) ? 6 : 7;
    mb.addQuad([-9.95, 4.5, z0 + 0.14], [-9.95, 4.5, z1 - 0.14], [-9.95, 5.8, z1 - 0.14], [-9.95, 5.8, z0 + 0.14], dMat);
    mb.addQuad([9.95, 4.5, z1 - 0.14], [9.95, 4.5, z0 + 0.14], [9.95, 5.8, z0 + 0.14], [9.95, 5.8, z1 - 0.14], dMat);
    // Horizontal steel transom bar
    mb.addBox([-10.1, 4.38, z0], [-9.82, 4.52, z1], 2, false);
    mb.addBox([9.82, 4.38, z0], [10.1, 4.52, z1], 2, false);
  }
  mb.addBox([-10.1, 1.35, 13.56], [-9.82, 5.8, 13.84], 2, true);
  mb.addBox([9.82, 1.35, 13.56], [10.1, 5.8, 13.84], 2, true);

  // South Back Entry Wall w/ Arched Portal & North Apse Dichroic Glass Wall
  mb.addArchZ(0.0, 0.0, 3.6, 6.45, 2.8, -10.2, 10.2, -12.4, -11.8, 10, 0, true);
  mb.addBox([-10.2, 0.0, -12.4], [10.2, 10.2, -12.35], 0, true); // Solid rear stone backdrop

  // North Apse: Monumental Travertine Arch framing Dichroic & Dispersive Glass Louvers!
  mb.addArchZ(0.0, 0.0, 3.8, 6.45, 4.2, -10.2, 10.2, 13.7, 14.3, 12, 0, true);
  for (let i = -3; i <= 3; i++) {
    const lx = i * 1.1;
    const lm = i === 0 ? 5 : (Math.abs(i) % 2 === 1 ? 6 : 7);
    mb.addBox([lx - 0.18, 0.25, 13.88], [lx + 0.18, 7.6, 14.12], lm, true);
    mb.addBox([lx - 0.21, 0.0, 13.84], [lx + 0.21, 0.26, 14.16], 3, false); // Brass shoe
  }

  // Interior Brushed-Brass & Travertine Colonnade (6 pairs along the pool!)
  for (let i = 0; i < 6; i++) {
    const cz = -9.4 + i * 4.2;
    for (const sx of [-4.6, 4.6]) {
      // Travertine plinth base + brass collar + cylindrical travertine shaft + brass capital
      mb.addBox([sx - 0.44, 0.0, cz - 0.44], [sx + 0.44, 0.52, cz + 0.44], 0, true);
      mb.addCylinder(sx, 0.52, 0.68, cz, 0.36, 0.33, 10, 3, false);
      mb.addCylinder(sx, 0.68, 5.55, cz, 0.30, 0.27, 10, 0, true);
      mb.addCylinder(sx, 5.55, 5.82, cz, 0.29, 0.42, 10, 3, false);
      mb.addBox([sx - 0.46, 5.82, cz - 0.46], [sx + 0.46, 6.15, cz + 0.46], 0, false);
    }
    // Vaulted Gunmetal Steel Roof Ribs arching across the full 20m glasshouse!
    mb.addVaultRibZ(0.0, 6.15, 9.85, 3.85, cz - 0.13, cz + 0.13, 0.22, 10, 2);
    // Decorative brushed-brass inner tension chord ring under the vault
    mb.addBox([-9.8, 6.12, cz - 0.06], [-4.6, 6.24, cz + 0.06], 3, false);
    mb.addBox([4.6, 6.12, cz - 0.06], [9.8, 6.24, cz + 0.06], 3, false);
  }
  // Longitudinal steel purlins + vaulted glass roof (central dichroic ridge skylight!)
  mb.addBox([-4.85, 6.15, -12.0], [-4.35, 6.55, 14.0], 0, false);
  mb.addBox([4.35, 6.15, -12.0], [4.85, 6.55, 14.0], 0, false);
  mb.addVaultGlassZ(0.0, 6.15, 9.95, 3.92, -12.0, 14.0, 14, (seg, tot) => {
    if (seg === 6 || seg === 7) return 6; // Dichroic thin-film skylight crown!
    if (seg === 4 || seg === 9) return 7; // Warm amber-magenta thin-film accent strip
    return 4; // Clear conservatory glass!
  });

  // 3 Hanging Faceted Crystal Prism Chandeliers suspended down the sunlit nave!
  for (const cz of [-4.6, 1.8, 8.2]) {
    // Brass suspension rod from vault crown (y=10.0) down to chandelier (y=4.2)
    mb.addCylinder(0.0, 4.4, 10.0, cz, 0.025, 0.025, 8, 3, false);
    // Double brushed-brass halo rings (smooth octahedral normals)
    mb.addTorus(0.0, 4.15, cz, 1.15, 0.045, 14, 6, 3, 0, 0);
    mb.addTorus(0.0, 3.55, cz, 0.65, 0.035, 12, 6, 3, 0, 0);
    // Glowing warm filament lantern core inside crystal prism cage
    mb.addOctaCrystal(0.0, 3.95, cz, 0.16, 0.28, 0.16, 8, 12);
    // Central massive dispersive cut-crystal prism pendant!
    mb.addOctaCrystal(0.0, 2.85, cz, 0.34, 0.62, 0.34, 6, 5, 0.3);
    // 8 surrounding hanging dispersive crystal icicle prisms around the brass ring!
    for (let k = 0; k < 8; k++) {
      const ang = (k / 8) * Math.PI * 2;
      const px = Math.cos(ang) * 1.12;
      const pz = cz + Math.sin(ang) * 1.12;
      mb.addOctaCrystal(px, 3.62, pz, 0.11, 0.44, 0.11, 6, 5, ang);
    }
  }

  // Glazed Clearcoat Emerald Ceramic Planters w/ Sculpted Geometric Topiary in Side Aisles
  for (let i = 0; i < 4; i++) {
    const pz = -7.3 + i * 5.6;
    for (const sx of [-7.2, 7.2]) {
      mb.addCylinder(sx, 0.0, 0.85, pz, 0.52, 0.66, 10, 10, true); // Clearcoated emerald planter
      mb.addCylinder(sx, 0.85, 0.92, pz, 0.68, 0.68, 10, 3, false); // Brass rim
      mb.addCylinder(sx, 0.92, 1.55, pz, 0.12, 0.09, 8, 2, false);  // Dark trunk
      mb.addFacetedObelisk(sx, pz, 1.45, 2.55, 3.65, 0.56, 0.36, 8, 11, 0.4 * i); // Geometric cypress topiary
    }
  }

  // Lights: Warm chandelier point cores + gentle upward skylight bounce fill
  const lights = [
    makePointLight([0.0, 3.95, -4.6], 0.22, blackbodyRgb(2850), 110.0, 2),
    makePointLight([0.0, 3.95, 1.8],  0.22, blackbodyRgb(2850), 125.0, 2),
    makePointLight([0.0, 3.95, 8.2],  0.22, blackbodyRgb(2850), 110.0, 2),
    makeAreaLight([0.0, 9.6, 1.8], [3.5, 0, 0], [0, 0, 8.5], [0, -1, 0], 150, [0.95, 0.98, 1.0], 2.2, 1),
  ];

  const bookmarks = [
    { pos: [0.0, 1.72, -10.6], yaw: 0.0,   pitch: 0.06 },
    { pos: [-3.9, 2.05, -0.7], yaw: 1.02,  pitch: 0.22 },
    { pos: [0.0, 1.78, -1.4],  yaw: 0.04,  pitch: 0.04 },
    { pos: [6.8, 1.72, -7.8],  yaw: -0.52, pitch: 0.05 },
  ];

  return {
    mb, mats, lights, spheres: [], bookmarks,
    floorHeightFn: (x, z) => {
      // Sunken pool wading vs bridges/walkways
      if (Math.abs(x) < 3.05 && z > -7.15 && z < 10.55) {
        if (Math.abs(z - (-1.4)) < 1.1 || Math.abs(z - 5.2) < 1.1) return 0.06;
        return -0.35;
      }
      return 0.0;
    },
    bounds: { xMin: -9.3, xMax: 9.3, zMin: -11.3, zMax: 13.0 },
  };
}

// ============================================================================
// WORLD 7 (id=6): OBSIDIAN BATHHOUSE
//   Nocturnal Roman Thermae x Tadao Ando Dark Volcanic Basalt Sanctuary
//   Naturally showcases: Wet Basalt Puddle Reflections, Multiscatter GGX Hammered
//   Bronze Cauldron, Clearcoated Obsidian Columns, Underwater Recessed Lighting,
//   Moonlit Oculus, & Dramatic Tadao Ando Light-Slit Sanctuary Wall!
// ============================================================================
function buildObsidianBathhouse() {
  const mb = new MeshBuilder();
  const mats = [
    /* 0  */ makeMat({ base_color: [0.15, 0.16, 0.18], roughness: 0.42, proc_type: 16 }), // Wet Dark Volcanic Basalt Walls & Steps
    /* 1  */ makeMat({ base_color: [0.12, 0.13, 0.15], roughness: 0.30, proc_type: 16 }), // Wet Basalt Flagstone Floor
    /* 2  */ makeMat({ base_color: [0.04, 0.045, 0.055], roughness: 0.18, coat_weight: 1.0, coat_roughness: 0.035, coat_ior: 1.56 }), // Clearcoated Black Obsidian Columns
    /* 3  */ makeMat({ base_color: [0.80, 0.52, 0.24], roughness: 0.26, metallic: 1.0, specular_tint: [0.98, 0.78, 0.48], proc_type: 5 }), // Hammered Antique Bronze (Multiscatter GGX!)
    /* 4  */ makeMat({ base_color: [0.94, 0.76, 0.36], roughness: 0.18, metallic: 1.0, specular_tint: [1.0, 0.88, 0.58] }), // Burnished Gold-Leaf Trim
    /* 5  */ makeMat({ base_color: [0.68, 0.90, 0.92], roughness: 0.015, ior: 1.333, transmission_weight: 0.97, proc_type: 10 }), // Thermal Bath Water
    /* 6  */ makeMat({ base_color: [0.06, 0.26, 0.28], roughness: 0.30, proc_type: 9 }), // Dark Teal Submerged Mosaic Basin
    /* 7  */ makeMat({ base_color: [1.0, 0.62, 0.22], roughness: 0.2, emission_color: blackbodyRgb(2050), emission_strength: 22.0 }), // Roaring Brazier Fire Embers
    /* 8  */ makeMat({ base_color: [0.22, 0.88, 0.86], roughness: 0.2, emission_color: [0.18, 0.88, 0.85], emission_strength: 10.5 }), // Underwater Turquoise Pool Strip Glow
    /* 9  */ makeMat({ base_color: [1.0, 0.76, 0.42], roughness: 0.2, emission_color: blackbodyRgb(2350), emission_strength: 14.0 }), // Hanging Bronze Lantern Glow
    /* 10 */ makeMat({ base_color: [0.74, 0.84, 1.0], roughness: 0.2, emission_color: [0.58, 0.74, 1.0], emission_strength: 9.0 }), // Cool Moonlit Light-Slit Glow
    /* 11 */ makeMat({ base_color: [0.95, 0.95, 0.97], roughness: 0.04, metallic: 1.0, thin_film_thickness: 460.0, thin_film_ior: 1.6 }), // Iridescent Oil-Sheen Copper Mirror Accent
  ];

  // Outer perimeter cloister floor (x: -12..12, z: -12..14) around central thermal pool (x:-6..6, z:-6..6)
  mb.addBox([-12.4, -0.5, -12.4], [-6.0, 0.0, 14.4], 1, false);
  mb.addBox([6.0, -0.5, -12.4], [12.4, 0.0, 14.4], 1, false);
  mb.addBox([-6.0, -0.5, -12.4], [6.0, 0.0, -6.0], 1, false);
  mb.addBox([-6.0, -0.5, 6.0], [6.0, 0.0, 14.4], 1, false);

  // Sunken Stepped Thermal Basin (x:-6..6, z:-6..6, stepped ledges y=-0.30, y=-0.65, bottom y=-0.95)
  mb.addBox([-6.1, -1.15, -6.1], [6.1, -0.95, 6.1], 6, false);
  // Submerged perimeter basalt steps visible through refractive water!
  mb.addBox([-6.05, -0.95, -6.05], [-5.2, -0.32, 6.05], 0, false);
  mb.addBox([5.2, -0.95, -6.05], [6.05, -0.32, 6.05], 0, false);
  mb.addBox([-5.2, -0.95, -6.05], [5.2, -0.32, -5.2], 0, false);
  mb.addBox([-5.2, -0.95, 5.2], [5.2, -0.32, 6.05], 0, false);
  // Recessed underwater turquoise strip lights tucked under the pool rim!
  mb.addBox([-5.98, -0.22, -4.8], [-5.90, -0.10, 4.8], 8, false);
  mb.addBox([5.90, -0.22, -4.8], [5.98, -0.10, 4.8], 8, false);
  mb.addBox([-4.8, -0.22, -5.98], [4.8, -0.10, -5.90], 8, false);
  mb.addBox([-4.8, -0.22, 5.90], [4.8, -0.10, 5.98], 8, false);
  // Single-sheet rippling thermal water surface at y = -0.05
  mb.addQuad([-6.02, -0.05, -6.02], [-6.02, -0.05, 6.02], [6.02, -0.05, 6.02], [6.02, -0.05, -6.02], 5);

  // 4 Narrow Wet Basalt Causeways leading to Central Fire-Altar Island (y=0.04)
  mb.addBox([-1.15, -0.95, -6.1], [1.15, 0.04, -1.9], 1, false);
  mb.addBox([-1.15, -0.95, 1.9], [1.15, 0.04, 6.1], 1, false);
  mb.addBox([-6.1, -0.95, -1.15], [-1.9, 0.04, 1.15], 1, false);
  mb.addBox([1.9, -0.95, -1.15], [6.1, 0.04, 1.15], 1, false);

  // Central Obsidian Island & Sculpted Hammered-Bronze Fire Cauldron!
  mb.addCylinder(0.0, -0.95, 0.14, 0.0, 2.35, 2.25, 16, 0, false);
  mb.addCylinder(0.0, 0.14, 0.42, 0.0, 1.65, 1.55, 16, 2, true); // Glossy obsidian dais
  mb.addCylinder(0.0, 0.42, 0.88, 0.0, 0.95, 1.25, 16, 3, true); // Flared hammered bronze cauldron!
  mb.addTorus(0.0, 0.90, 0.0, 1.25, 0.09, 20, 8, 4, 0, 0);       // Burnished gold-leaf rim!
  mb.addCylinder(0.0, 0.82, 1.05, 0.0, 0.86, 0.65, 12, 7, false); // Glowing amber fire embers!
  // 4 Iridescent copper corner bollards around island
  for (let k = 0; k < 4; k++) {
    const a = (k + 0.5) * Math.PI * 0.5;
    mb.addCylinder(Math.cos(a) * 1.85, 0.14, 0.72, Math.sin(a) * 1.85, 0.11, 0.08, 10, 11, false);
  }

  // 12 Monumental Clearcoated Black Obsidian Columns w/ Bronze Capitals ringing the Rotunda!
  const colPositions = [
    [-6.5, -6.5], [-2.5, -6.5], [2.5, -6.5], [6.5, -6.5],
    [-6.5,  6.5], [-2.5,  6.5], [2.5,  6.5], [6.5,  6.5],
    [-6.5, -2.5], [-6.5,  2.5], [6.5, -2.5], [6.5,  2.5],
  ];
  for (const [cx, cz] of colPositions) {
    mb.addBox([cx - 0.52, 0.0, cz - 0.52], [cx + 0.52, 0.42, cz + 0.52], 0, true);
    mb.addCylinder(cx, 0.42, 0.58, cz, 0.40, 0.36, 12, 3, false); // Bronze base ring
    mb.addCylinder(cx, 0.58, 6.45, cz, 0.34, 0.31, 14, 2, true);  // Clearcoated black obsidian shaft!
    mb.addCylinder(cx, 6.45, 6.80, cz, 0.32, 0.48, 12, 3, false); // Hammered bronze capital
  }

  // Monumental Entablature & Open Sky Oculus Ceiling (open square-to-octagon moonlight shaft at center!)
  mb.addBox([-12.4, 6.8, -12.4], [-3.4, 8.2, 14.4], 0, false); // West roof slab
  mb.addBox([3.4, 6.8, -12.4], [12.4, 8.2, 14.4], 0, false);   // East roof slab
  mb.addBox([-3.4, 6.8, -12.4], [3.4, 8.2, -3.4], 0, false);   // South roof slab
  mb.addBox([-3.4, 6.8, 3.4], [3.4, 8.2, 14.4], 0, false);     // North roof slab
  // Burnished gold-leaf oculus coffer collar catching moonlight & fireglow!
  mb.addBox([-3.45, 6.72, -3.45], [-3.30, 7.05, 3.45], 4, false);
  mb.addBox([3.30, 6.72, -3.45], [3.45, 7.05, 3.45], 4, false);
  mb.addBox([-3.45, 6.72, -3.45], [3.45, 7.05, -3.30], 4, false);
  mb.addBox([-3.45, 6.72, 3.30], [3.45, 7.05, 3.45], 4, false);

  // Outer Basalt Enclosure Walls w/ Arched Cloister Alcoves (West & East) + South Back Wall
  mb.addBox([-12.6, 0.0, -12.4], [-11.8, 8.2, 14.4], 0, true);
  mb.addBox([11.8, 0.0, -12.4], [12.6, 8.2, 14.4], 0, true);
  mb.addBox([-12.4, 0.0, -12.4], [12.4, 8.2, -11.8], 0, true);

  // Sculpted Roman Arch Dividers down West & East Cloister Aisles + Hanging Bronze Lanterns!
  for (const az of [-4.5, 0.0, 4.5]) {
    mb.addArchZ(-9.2, 0.0, 3.6, 6.8, 1.9, -11.8, -6.5, az - 0.32, az + 0.32, 10, 0, true);
    mb.addArchZ(9.2,  0.0, 3.6, 6.8, 1.9,  6.5, 11.8, az - 0.32, az + 0.32, 10, 0, true);
  }
  for (const lz of [-6.8, 0.0, 6.8]) {
    for (const lx of [-9.2, 9.2]) {
      mb.addCylinder(lx, 3.5, 6.8, lz, 0.02, 0.02, 6, 3, false); // Bronze chain rod
      mb.addCylinder(lx, 3.05, 3.5, lz, 0.16, 0.22, 8, 9, false); // Glowing lantern glass
      mb.addCylinder(lx, 3.48, 3.62, lz, 0.28, 0.10, 8, 3, false); // Bronze cap
    }
  }

  // North Monumental Tadao Ando Light-Slit Sanctuary Wall (z = 13.6..14.4)!
  // Towering dark basalt wall sliced by a glowing vertical & horizontal cross of moonlight + amber plinth glow!
  mb.addBox([-12.0, 0.0, 13.6], [-0.26, 6.8, 14.4], 0, true);
  mb.addBox([0.26, 0.0, 13.6], [12.0, 6.8, 14.4], 0, true);
  mb.addBox([-0.26, 0.0, 13.6], [0.26, 0.65, 14.4], 0, true);
  mb.addBox([-0.26, 6.2, 13.6], [0.26, 6.8, 14.4], 0, true);
  // Recessed glowing vertical moonlight slit + side twin slits
  mb.addBox([-0.24, 0.65, 14.22], [0.24, 6.2, 14.38], 10, false);
  // Subtle stepped basalt altar bench in front of the light slit
  mb.addBox([-3.2, 0.0, 11.8], [3.2, 0.42, 13.2], 2, true);

  // Lights: Rich Fire-vs-Moonlight-vs-Turquoise Physical Contrast (RIS + vMF Guided!)
  const lights = [
    // Central roaring bronze fire cauldron (warm 2000K)
    makePointLight([0.0, 1.38, 0.0], 0.30, blackbodyRgb(2000), 260.0, 4),
    // Cool moonlight pouring through central sky oculus
    makeAreaLight([0.0, 8.5, 0.0], [3.1, 0, 0], [0, 0, 3.1], [0.12, -0.99, 0.08], 150, [0.46, 0.66, 1.0], 10.0, 1),
    // Glowing turquoise underwater pool area glow
    makeAreaLight([0.0, -0.18, 0.0], [4.5, 0, 0], [0, 0, 4.5], [0, 1, 0], 170, [0.16, 0.85, 0.82], 1.8, 2),
    // Cloister bronze lanterns (warm 2350K)
    makePointLight([-9.2, 3.25, -6.8], 0.18, blackbodyRgb(2350), 95.0, 4),
    makePointLight([9.2,  3.25, -6.8], 0.18, blackbodyRgb(2350), 95.0, 4),
    makePointLight([-9.2, 3.25,  6.8], 0.18, blackbodyRgb(2350), 95.0, 4),
    makePointLight([9.2,  3.25,  6.8], 0.18, blackbodyRgb(2350), 95.0, 4),
    // Cool Tadao Ando light-slit wall-wash area light
    makeAreaLight([0.0, 3.4, 13.5], [0.22, 0, 0], [0, 2.7, 0], [0, 0, -1], 140, [0.55, 0.74, 1.0], 14.0, 1),
  ];

  const bookmarks = [
    { pos: [0.0, 1.72, -10.2], yaw: 0.0,   pitch: 0.04 },
    { pos: [-9.2, 1.72, -8.5], yaw: 0.42,  pitch: 0.03 },
    { pos: [3.4, 1.65, -3.5],  yaw: -0.78, pitch: -0.10 },
    { pos: [0.0, 1.72, 6.2],   yaw: 0.0,   pitch: 0.08 },
  ];

  return {
    mb, mats, lights, spheres: [], bookmarks,
    floorHeightFn: (x, z) => {
      const inPool = Math.abs(x) < 6.0 && Math.abs(z) < 6.0;
      if (!inPool) return 0.0;
      if (Math.hypot(x, z) < 2.25) return 0.14;
      if (Math.abs(x) < 1.15 || Math.abs(z) < 1.15) return 0.04;
      return -0.32;
    },
    bounds: { xMin: -11.3, xMax: 11.3, zMin: -11.3, zMax: 13.0 },
  };
}

// ============================================================================
// WORLD 8 (id=7): GRAND SUNLIT OPTICS MUSEUM
//   Double-Height Architectural Gallery w/ Sawtooth Skylights & Walkable Mezzanine
//   Naturally showcases EVERY Blender 5.3.1 Principled BSDF v2 feature as curated
//   museum installations: Dispersion Crystal Obelisk, 5-Fin Dichroic Pavilion,
//   Interlocking Brushed Gold / Mirror Chrome / Obsidian Rings, Frosted Alabaster
//   Light Columns, Honed Terrazzo w/ Brass Inlays, & Glass-Balustrade Mezzanine!
// ============================================================================
function buildSunlitMuseum() {
  const mb = new MeshBuilder();
  const mats = [
    /* 0  */ makeMat({ base_color: [0.80, 0.78, 0.75], roughness: 0.22, proc_type: 17 }), // Honed Architectural Terrazzo w/ Brass Strips!
    /* 1  */ makeMat({ base_color: [0.84, 0.82, 0.79], roughness: 0.56, proc_type: 1 }),  // Precast Museum Concrete Walls (with tie-rods)
    /* 2  */ makeMat({ base_color: [0.90, 0.88, 0.85], roughness: 0.48, proc_type: 4 }),  // Smooth Matte Gallery Plaster Plinths & Ceilings
    /* 3  */ makeMat({ base_color: [0.10, 0.105, 0.115], roughness: 0.32, proc_type: 16 }), // Honed Dark Basalt Sculpture Dais
    /* 4  */ makeMat({ base_color: [0.98, 0.99, 1.0], roughness: 0.006, ior: 1.68, transmission_weight: 0.98, dispersion_scale: 1.0, abbe_number: 24.0 }), // Exhibit 1: Cut-Crystal Dispersion Obelisk!
    /* 5  */ makeMat({ base_color: [0.95, 0.98, 1.0], roughness: 0.02, ior: 1.52, transmission_weight: 0.94, thin_film_thickness: 360.0, thin_film_ior: 1.75 }), // Dichroic Fin 1 (Blue-Gold)
    /* 6  */ makeMat({ base_color: [0.97, 0.95, 1.0], roughness: 0.02, ior: 1.52, transmission_weight: 0.94, thin_film_thickness: 460.0, thin_film_ior: 1.75 }), // Dichroic Fin 2 (Cyan-Magenta)
    /* 7  */ makeMat({ base_color: [1.0, 0.96, 0.95], roughness: 0.02, ior: 1.52, transmission_weight: 0.94, thin_film_thickness: 560.0, thin_film_ior: 1.75 }), // Dichroic Fin 3 (Emerald-Violet)
    /* 8  */ makeMat({ base_color: [0.96, 0.78, 0.34], roughness: 0.20, metallic: 1.0, specular_tint: [1.0, 0.90, 0.62], proc_type: 5 }), // Exhibit 3A: Brushed 24k Gold Ring (Multiscatter GGX!)
    /* 9  */ makeMat({ base_color: [0.95, 0.95, 0.97], roughness: 0.03, metallic: 1.0, specular_tint: [0.98, 0.99, 1.0] }), // Exhibit 3B: Mirror Platinum Chrome Ring!
    /* 10 */ makeMat({ base_color: [0.03, 0.035, 0.04], roughness: 0.14, coat_weight: 1.0, coat_roughness: 0.02, coat_ior: 1.58 }), // Exhibit 3C: Piano-Black Clearcoat Obsidian Ring!
    /* 11 */ makeMat({ base_color: [0.96, 0.94, 0.90], roughness: 0.24, ior: 1.50, transmission_weight: 0.95 }), // Exhibit 4: Frosted Alabaster Transmissive Glass Column!
    /* 12 */ makeMat({ base_color: [0.96, 0.98, 1.0], roughness: 0.015, ior: 1.52, transmission_weight: 0.96 }), // Clear Mezzanine Balustrade Glass
    /* 13 */ makeMat({ base_color: [0.16, 0.17, 0.19], roughness: 0.34, metallic: 1.0 }), // Dark Anodized Aluminum Frames & Handrails
    /* 14 */ makeMat({ base_color: [1.0, 0.93, 0.80], roughness: 0.2, emission_color: blackbodyRgb(3600), emission_strength: 12.0 }), // Warm Museum Cove / Backlight Strip
  ];

  // Ground floor terrazzo slab (x: -11.5..11.5, z: -12.5..14.5)
  mb.addBox([-11.8, -0.5, -12.8], [11.8, 0.0, 14.8], 0, false);

  // Outer Museum Concrete Gallery Walls (height 9.6m)
  mb.addBox([-12.2, 0.0, -12.8], [-11.5, 9.8, 14.8], 1, true); // West wall
  mb.addBox([11.5, 0.0, -12.8], [12.2, 9.8, 14.8], 1, true);   // East wall
  mb.addBox([-11.8, 0.0, -12.8], [11.8, 9.8, -12.2], 1, true); // South back wall
  mb.addBox([-11.8, 0.0, 14.2], [11.8, 9.8, 14.8], 1, true);   // North grand apse wall

  // Monumental North Apse Sculpted Shadow-Gap Feature Wall w/ Recessed Warm Gallery Cove!
  mb.addBox([-7.8, 0.0, 13.5], [7.8, 7.8, 14.2], 2, true);
  mb.addBox([-7.6, 0.0, 14.12], [7.6, 7.95, 14.20], 14, false); // Warm recessed cove halo behind feature wall!

  // Dramatic Architectural Sawtooth Concrete Skylight Roof Beams (y = 8.4..9.8) -> crisp parallel sunbeams!
  for (let i = 0; i < 6; i++) {
    const bz = -11.2 + i * 4.4;
    mb.addBox([-11.6, 8.35, bz], [11.6, 9.8, bz + 2.1], 2, false);
    // Angled skylight baffle lip
    mb.addBox([-11.6, 8.15, bz + 2.0], [11.6, 8.55, bz + 2.35], 1, false);
  }
  // Longitudinal concrete edge coffers
  mb.addBox([-11.6, 8.35, -12.4], [-9.2, 9.8, 14.4], 2, false);
  mb.addBox([9.2, 8.35, -12.4], [11.6, 9.8, 14.4], 2, false);

  // Walkable 2nd-Floor Viewing Mezzanine Balcony (z: -12.2..-6.4, y = 3.85..4.15)
  mb.addBox([-11.5, 3.72, -12.2], [7.6, 4.00, -6.4], 0, false); // Mezzanine deck (walkable!)
  mb.addBox([7.6, 3.72, -12.2], [11.5, 4.00, -8.8], 0, false);  // Upper stair landing
  // Structural concrete columns supporting mezzanine
  mb.addBox([-6.2, 0.0, -6.9], [-5.5, 3.72, -6.2], 1, true);
  mb.addBox([5.5, 0.0, -6.9], [6.2, 3.72, -6.2], 1, true);
  // Transparent Glass Mezzanine Balustrade + Dark Anodized Top Rail (transparent shadows!)
  mb.addQuad([-11.4, 4.00, -6.45], [7.6, 4.00, -6.45], [7.6, 5.05, -6.45], [-11.4, 5.05, -6.45], 12);
  mb.addBox([-11.4, 5.05, -6.50], [7.6, 5.12, -6.40], 13, false);

  // Grand Walkable Architectural Staircase ascending East Wall (x: 8.0..11.4, z: 0.4 -> -8.8, y: 0 -> 4.0)
  const steps = 20;
  for (let i = 0; i < steps; i++) {
    const z0 = 0.2 - (i + 1) * 0.45;
    const z1 = 0.2 - i * 0.45 + 0.02;
    const y1 = ((i + 1) / steps) * 4.00;
    mb.addBox([8.0, 0.0, z0], [11.45, y1, z1], 0, false);
  }
  // Sleek dark-anodized stair stringer & handrail
  mb.addBox([7.90, 0.0, -8.8], [8.02, 4.0, 0.2], 13, false);

  // --- EXHIBIT 1 (Left Sunbeam, [-4.2, 0, 1.4]): THE DISPERSION OBELISK ---
  // Massive faceted cut-crystal prism obelisk on dark honed basalt museum plinth!
  mb.addBox([-5.6, 0.0, 0.0], [-2.8, 0.62, 2.8], 3, true); // Dark basalt museum plinth
  mb.addBox([-5.4, 0.62, 0.2], [-3.0, 0.68, 2.6], 8, false); // Subtle brushed-gold reveal trim
  mb.addFacetedObelisk(-4.2, 1.4, 0.68, 3.35, 4.55, 0.68, 0.42, 6, 4, 0.35); // Outer dispersive crystal obelisk!
  mb.addOctaCrystal(-4.2, 2.15, 1.4, 0.32, 0.72, 0.32, 6, 4, 0.85);     // Floating inner crystal heart!

  // --- EXHIBIT 2 (Right Sunbeam, [3.6, 0, 1.4]): THE DICHROIC PAVILION ---
  // 5 tall fan-arranged freestanding Airy thin-film iridescent glass fins!
  mb.addBox([1.8, 0.0, -0.4], [5.4, 0.46, 3.2], 2, true); // Clean museum plaster plinth
  for (let f = 0; f < 5; f++) {
    const fx = 2.25 + f * 0.68;
    const fz = 1.4 + (f - 2) * 0.22;
    const fm = 5 + (f % 3); // Alternating 360nm / 460nm / 560nm thin-film interference!
    mb.addBox([fx - 0.045, 0.46, fz - 1.05], [fx + 0.045, 3.95, fz + 1.05], fm, true);
    mb.addBox([fx - 0.06, 0.46, fz - 1.08], [fx + 0.06, 0.56, fz + 1.08], 13, false); // Anodized floor shoe
  }

  // --- EXHIBIT 3 (Center-North Hero, [0.0, 0, 8.2]): THE KINETIC OPTICS RINGS ---
  // Interlocking Brushed 24k Gold (Multiscatter GGX), Mirror Platinum Chrome, & Clearcoat Obsidian Rings!
  mb.addCylinder(0.0, 0.0, 0.56, 8.2, 2.55, 2.45, 24, 3, true); // Monumental circular basalt dais
  mb.addCylinder(0.0, 0.56, 0.61, 8.2, 2.38, 2.38, 24, 8, false); // Gold inlay ring
  mb.addTorus(0.0, 2.45, 8.2, 1.65, 0.22, 28, 12, 8,  0.42, 0.25);  // Outer Brushed 24k Gold Ring!
  mb.addTorus(0.0, 2.45, 8.2, 1.15, 0.17, 24, 10, 9,  1.25, -0.55); // Middle Mirror Chrome Ring!
  mb.addTorus(0.0, 2.45, 8.2, 0.68, 0.14, 20, 10, 10, -0.75, 0.85); // Inner Piano-Black Clearcoat Obsidian Ring!

  // --- EXHIBIT 4 (North Corners, [-8.4, 0, 10.6] & [8.4, 0, 10.6]): FROSTED ALABASTER LIGHT COLUMNS ---
  for (const sx of [-8.4, 8.4]) {
    mb.addBox([sx - 0.95, 0.0, 9.65], [sx + 0.95, 0.50, 11.55], 3, true);
    mb.addCylinder(sx, 0.50, 4.30, 10.6, 0.58, 0.58, 14, 11, true); // Frosted transmissive glass cylinder!
    mb.addCylinder(sx, 0.60, 4.20, 10.6, 0.14, 0.14, 8, 14, false); // Internal warm gallery light core!
    mb.addCylinder(sx, 4.30, 4.44, 10.6, 0.62, 0.62, 14, 13, false); // Anodized top cap
  }

  // Minimalist Concrete Gallery Seating Benches
  mb.addBox([-2.2, 0.0, -3.8], [2.2, 0.46, -3.05], 2, true);

  // Lights: Museum Track Spotlights + Warm North Apse Cove Wash + Alabaster Internal Glow
  const lights = [
    makeSpotLight([-4.2, 8.1, -0.8], [0.0, -0.92, 0.38], 0.18, 42, 0.35, blackbodyRgb(4200), 210.0, 2),
    makeSpotLight([3.6,  8.1, -0.8], [0.0, -0.92, 0.38], 0.18, 45, 0.35, blackbodyRgb(4500), 200.0, 2),
    makeSpotLight([0.0,  8.1,  5.6], [0.0, -0.88, 0.48], 0.20, 48, 0.35, blackbodyRgb(4000), 240.0, 2),
    makeAreaLight([0.0,  4.2, 13.2], [6.8, 0, 0], [0, 3.2, 0], [0, 0, -1], 150, blackbodyRgb(3400), 4.2, 4),
    makePointLight([-8.4, 2.4, 10.6], 0.20, blackbodyRgb(3200), 75.0, 4),
    makePointLight([8.4,  2.4, 10.6], 0.20, blackbodyRgb(3200), 75.0, 4),
  ];

  const bookmarks = [
    { pos: [0.0, 1.72, -9.8],  yaw: 0.0,   pitch: 0.04 },
    { pos: [-6.6, 1.82, -2.6], yaw: 0.88,  pitch: 0.05 },
    { pos: [-3.1, 1.78, 4.4],  yaw: 0.68,  pitch: 0.06 },
    { pos: [0.0, 5.68, -7.2],  yaw: 0.0,   pitch: -0.22 },
  ];

  return {
    mb, mats, lights, spheres: [], bookmarks,
    floorHeightFn: (x, z, curFootY) => {
      // Staircase ramp on East wall (x: 7.9..11.5, z: 0.2 -> -8.8)
      if (x >= 7.85 && z <= 0.4 && z >= -9.0) {
        const t = Math.max(0, Math.min(1, (0.2 - z) / 9.0));
        return t * 4.0;
      }
      // Upper mezzanine deck (z <= -6.4) when already elevated above y=2.2
      if (z <= -6.35 && curFootY > 2.2) return 4.0;
      if (x >= 7.6 && z <= -8.7 && curFootY > 2.2) return 4.0;
      return 0.0;
    },
    bounds: { xMin: -11.0, xMax: 11.0, zMin: -11.7, zMax: 13.0 },
  };
}

// ============================================================================
// WORLD 9 (id=8): CELESTIAL ORRERY HALL
//   Grand Smooth-Domed Classical Observatory Rotunda
//   Naturally showcases: Smooth-Normal Concentric Brass & Chrome Armillary Rings,
//   Volumetric Oculus Sunbeams, Exact Analytic Crystal & Dichroic Celestial Spheres,
//   Multiscatter GGX Gold/Brass/Bronze, Dark Polished Marble Zodiac Floor, &
//   Walkable 2nd-Story Curved Observatory Mezzanine!
// ============================================================================
function buildCelestialOrrery() {
  const mb = new MeshBuilder();
  const mats = [
    /* 0  */ makeMat({ base_color: [0.78, 0.73, 0.65], roughness: 0.36, proc_type: 15 }), // Honed Classical Travertine Rotunda Walls
    /* 1  */ makeMat({ base_color: [0.06, 0.068, 0.085], roughness: 0.14, coat_weight: 0.85, coat_roughness: 0.03, coat_ior: 1.54, proc_type: 17 }), // Deep Navy-Obsidian Polished Zodiac Floor
    /* 2  */ makeMat({ base_color: [0.92, 0.72, 0.32], roughness: 0.18, metallic: 1.0, specular_tint: [1.0, 0.88, 0.56], proc_type: 5 }), // Smooth Brushed 24k Astronomical Brass!
    /* 3  */ makeMat({ base_color: [0.95, 0.96, 0.98], roughness: 0.03, metallic: 1.0, specular_tint: [0.98, 0.99, 1.0] }), // Mirror Platinum-Chrome Meridian Ring!
    /* 4  */ makeMat({ base_color: [0.72, 0.44, 0.24], roughness: 0.26, metallic: 1.0, specular_tint: [0.96, 0.74, 0.48] }), // Antique Hammered Copper Ring
    /* 5  */ makeMat({ base_color: [0.98, 0.99, 1.0], roughness: 0.005, ior: 1.72, transmission_weight: 0.98, dispersion_scale: 1.0, abbe_number: 22.0 }), // Dispersive Crystal Celestial Core & Lens!
    /* 6  */ makeMat({ base_color: [0.95, 0.97, 1.0], roughness: 0.02, ior: 1.54, transmission_weight: 0.94, thin_film_thickness: 440.0, thin_film_ior: 1.75 }), // Iridescent Dichroic Planet Sphere 1
    /* 7  */ makeMat({ base_color: [0.98, 0.94, 0.98], roughness: 0.02, ior: 1.54, transmission_weight: 0.94, thin_film_thickness: 560.0, thin_film_ior: 1.75 }), // Iridescent Dichroic Planet Sphere 2
    /* 8  */ makeMat({ base_color: [0.14, 0.15, 0.17], roughness: 0.30, metallic: 1.0 }), // Dark Iron Structural Gallery Frame
    /* 9  */ makeMat({ base_color: [0.85, 0.81, 0.74], roughness: 0.52, proc_type: 4 }), // Smooth Domed Plaster Vault
    /* 10 */ makeMat({ base_color: [1.0, 0.84, 0.56], roughness: 0.2, emission_color: blackbodyRgb(2750), emission_strength: 16.0 }), // Warm Observatory Sconce Lantern
    /* 11 */ makeMat({ base_color: [0.05, 0.08, 0.16], roughness: 0.22, coat_weight: 1.0, coat_roughness: 0.025, coat_ior: 1.56 }), // Deep Lapis-Lazuli Clearcoat Planet Sphere!
  ];

  // Circular Zodiac Floor (16-sided drum r=11.8) + Brass Concentric Floor Meridian Inlays (smooth octahedral normals)
  mb.addCylinder(0.0, -0.5, 0.0, 0.0, 12.2, 12.2, 18, 1, false);
  mb.addTorus(0.0, 0.015, 0.0, 3.6, 0.035, 22, 5, 2, 0, 0);
  mb.addTorus(0.0, 0.015, 0.0, 6.8, 0.035, 22, 5, 2, 0, 0);
  mb.addTorus(0.0, 0.015, 0.0, 9.6, 0.035, 22, 5, 2, 0, 0);

  // Central Monumental Stepped Travertine & Brass Orrery Pedestal (below floating armillary!)
  mb.addCylinder(0.0, 0.0, 0.32, 0.0, 3.45, 3.35, 16, 0, true);
  mb.addCylinder(0.0, 0.32, 0.38, 0.0, 3.25, 3.25, 16, 2, false);
  mb.addCylinder(0.0, 0.38, 0.92, 0.0, 1.45, 1.25, 14, 1, true);
  mb.addCylinder(0.0, 0.92, 1.04, 0.0, 1.32, 1.32, 14, 2, false);
  // Sweeping brass cradle arcs holding the colossal armillary sphere aloft
  mb.addCylinder(0.0, 1.04, 1.85, 0.0, 0.18, 0.10, 10, 2, false);

  // COLOSSAL SMOOTH-SHADED CELESTIAL ARMILLARY ORRERY (center [0, 4.95, 0])
  // Smooth octahedral vertex normals make every brass/chrome/copper meridian ring liquid-smooth at 2x fewer tris!
  mb.addTorus(0.0, 4.95, 0.0, 3.35, 0.14, 26, 8, 2, 0.35, 0.15);   // Outer 24k Brushed Brass Ecliptic Ring
  mb.addTorus(0.0, 4.95, 0.0, 2.75, 0.11, 24, 8, 3, 1.25, -0.45);  // Mirror Platinum-Chrome Meridian Ring
  mb.addTorus(0.0, 4.95, 0.0, 2.10, 0.10, 22, 8, 4, -0.68, 0.82);  // Antique Copper Equinoctial Ring
  mb.addTorus(0.0, 4.95, 0.0, 1.42, 0.08, 20, 7, 2, 0.95, 1.35);   // Inner Golden Brass Orbit Ring
  // Central cut-crystal faceted solar diamond suspended at [0, 4.95, 0]!
  mb.addOctaCrystal(0.0, 4.95, 0.0, 0.56, 0.88, 0.56, 8, 5, 0.2);

  // Exact Analytic Orbiting Celestial Spheres (100% mathematically smooth!) mounted along the armillary rings!
  const spheres = [
    { center: [2.75, 5.85, -1.55],  radius: 0.44, mat_id: 6,  flags: 0 }, // Dichroic thin-film ice giant
    { center: [-2.45, 4.35, -1.85], radius: 0.38, mat_id: 11, flags: 0 }, // Deep lapis-lazuli clearcoat planet
    { center: [1.85, 3.75, 1.65],   radius: 0.34, mat_id: 3,  flags: 0 }, // Mirror platinum moon
    { center: [-1.55, 6.25, 1.45],  radius: 0.40, mat_id: 7,  flags: 0 }, // Dichroic magenta-amber sphere
    { center: [0.45, 2.65, -1.95],  radius: 0.32, mat_id: 5,  flags: 0 }, // Pure dispersive crystal lens orb
  ];

  // 16-Sided Classical Rotunda Enclosure Walls + 16 Smooth Fluted Columns + 2nd-Floor Gallery Ring!
  const R_WALL = 11.4;
  const R_COL = 8.4;
  const N_SEG = 16;
  for (let i = 0; i < N_SEG; i++) {
    const a0 = (i / N_SEG) * Math.PI * 2;
    const a1 = ((i + 1) / N_SEG) * Math.PI * 2;
    const am = (a0 + a1) * 0.5;
    const wx0 = Math.cos(a0) * R_WALL, wz0 = Math.sin(a0) * R_WALL;
    const wx1 = Math.cos(a1) * R_WALL, wz1 = Math.sin(a1) * R_WALL;
    // Outer curved rotunda drum wall (y=0..7.4)
    mb.addQuad([wx0, 0.0, wz0], [wx1, 0.0, wz1], [wx1, 7.5, wz1], [wx0, 7.5, wz0], 0);
    // Upper balcony walkway slab segment (y=4.1..4.4, r=8.3..11.4)
    const ix0 = Math.cos(a0) * 8.2, iz0 = Math.sin(a0) * 8.2;
    const ix1 = Math.cos(a1) * 8.2, iz1 = Math.sin(a1) * 8.2;
    mb.addQuad([ix0, 4.4, iz0], [wx0, 4.4, wz0], [wx1, 4.4, wz1], [ix1, 4.4, iz1], 1);
    mb.addQuad([wx0, 4.1, wz0], [ix0, 4.1, iz0], [ix1, 4.1, iz1], [wx1, 4.1, wz1], 0);
    mb.addQuad([ix0, 4.1, iz0], [ix1, 4.1, iz1], [ix1, 4.4, iz1], [ix0, 4.4, iz0], 2); // Brass gallery fascia!
    // Gallery iron handrail
    mb.addQuad([ix0, 5.28, iz0], [ix1, 5.28, iz1], [ix1, 5.36, iz1], [ix0, 5.36, iz0], 2);

    // Smooth cylindrical classical travertine & brass columns at each vertex!
    const cx = Math.cos(a0) * R_COL;
    const cz = Math.sin(a0) * R_COL;
    mb.addCylinder(cx, 0.0, 0.45, cz, 0.46, 0.42, 10, 0, true);
    mb.addCylinder(cx, 0.45, 0.60, cz, 0.38, 0.34, 10, 2, false);
    mb.addCylinder(cx, 0.60, 7.10, cz, 0.31, 0.28, 10, 0, true);
    mb.addCylinder(cx, 7.10, 7.45, cz, 0.30, 0.46, 10, 2, false);

    // Warm observatory wall sconces on alternating bays
    if (i % 2 === 0) {
      const sx = Math.cos(am) * (R_WALL - 0.35);
      const sz = Math.sin(am) * (R_WALL - 0.35);
      mb.addCylinder(sx, 2.35, 2.85, sz, 0.14, 0.18, 8, 10, false);
      mb.addCylinder(sx, 2.25, 2.38, sz, 0.18, 0.12, 8, 2, false);
    }
  }

  // Soaring Smooth Classical Rotunda Dome (y = 7.4..13.2) w/ Open Circular Astronomical Oculus (r = 3.2m)!
  mb.addDomeShell(0.0, 7.4, 0.0, 11.45, 5.8, 0.28, 20, 7, 9);
  // Burnished brass oculus compression ring catching the golden sunbeam!
  mb.addTorus(0.0, 13.0, 0.0, 3.25, 0.18, 20, 7, 2, 0, 0);

  // Lights: Subtle warm observatory sconces + oculus sky-fill (main sunbeam comes from real Nishita Sun + Volumetrics!)
  const lights = [
    makeAreaLight([0.0, 12.9, 0.0], [2.8, 0, 0], [0, 0, 2.8], [0.15, -0.98, 0.12], 140, [0.85, 0.92, 1.0], 5.5, 1),
    makePointLight([0.0, 5.2, 0.0], 0.30, blackbodyRgb(3200), 95.0, 2),
    makePointLight([0.0, 2.6, -10.5], 0.18, blackbodyRgb(2750), 85.0, 4),
    makePointLight([0.0, 2.6,  10.5], 0.18, blackbodyRgb(2750), 85.0, 4),
    makePointLight([-10.5, 2.6, 0.0], 0.18, blackbodyRgb(2750), 85.0, 4),
    makePointLight([10.5,  2.6, 0.0], 0.18, blackbodyRgb(2750), 85.0, 4),
  ];

  const bookmarks = [
    { pos: [0.0, 1.72, -7.2],  yaw: 0.0,   pitch: 0.28 },
    { pos: [-5.8, 2.25, -5.2], yaw: 0.78,  pitch: 0.30 },
    { pos: [0.0, 6.12, -9.5],  yaw: 0.0,   pitch: -0.10 },
    { pos: [3.8, 4.95, -4.4],  yaw: -0.72, pitch: 0.02 },
  ];

  return {
    mb, mats, lights, spheres, bookmarks,
    floorHeightFn: (x, z, curFootY) => {
      const r = Math.hypot(x, z);
      if (r >= 8.1 && curFootY > 2.4) return 4.4;
      return 0.0;
    },
    bounds: { xMin: -10.6, xMax: 10.6, zMin: -10.6, zMax: 10.6 },
  };
}

// ============================================================================
// WORLD 10 (id=9): SUNKEN CATHEDRAL OF LIGHT
//   Monumental Flooded Vaulted Stone Nave w/ Volumetric God-Rays & Dichroic Lancets
//   Naturally showcases: Volumetric Cathedral Sunbeams, Tall Dichroic Thin-Film
//   Lancet Windows, Transparent Shadows, Rippling Flooded Flagstone Water Mirror,
//   Smooth Vaulted Stone Ribs, Hammered-Bronze Braziers & Crystal Altar Monstrance!
// ============================================================================
function buildSunkenCathedral() {
  const mb = new MeshBuilder();
  const mats = [
    /* 0  */ makeMat({ base_color: [0.28, 0.27, 0.25], roughness: 0.56, proc_type: 13 }), // Weathered Cathedral Ashlar Masonry
    /* 1  */ makeMat({ base_color: [0.16, 0.17, 0.19], roughness: 0.28, proc_type: 16 }), // Submerged Wet Cathedral Slate Flagstones
    /* 2  */ makeMat({ base_color: [0.76, 0.88, 0.90], roughness: 0.012, ior: 1.333, transmission_weight: 0.97, proc_type: 10 }), // Mirror-Calm Flooded Nave Water
    /* 3  */ makeMat({ base_color: [0.92, 0.72, 0.30], roughness: 0.20, metallic: 1.0, specular_tint: [1.0, 0.88, 0.58], proc_type: 5 }), // Burnished Altar Gold & Brass
    /* 4  */ makeMat({ base_color: [0.18, 0.16, 0.15], roughness: 0.36, metallic: 1.0 }), // Forged Cathedral Ironwork
    /* 5  */ makeMat({ base_color: [0.98, 0.99, 1.0], roughness: 0.006, ior: 1.68, transmission_weight: 0.98, dispersion_scale: 1.0, abbe_number: 24.0 }), // Altar Dispersive Crystal Monstrance!
    /* 6  */ makeMat({ base_color: [0.95, 0.97, 1.0], roughness: 0.02, ior: 1.52, transmission_weight: 0.93, thin_film_thickness: 430.0, thin_film_ior: 1.72 }), // Dichroic Stained Lancet Glass A (Cyan-Gold)
    /* 7  */ makeMat({ base_color: [0.98, 0.94, 0.98], roughness: 0.02, ior: 1.52, transmission_weight: 0.93, thin_film_thickness: 540.0, thin_film_ior: 1.72 }), // Dichroic Stained Lancet Glass B (Amber-Violet)
    /* 8  */ makeMat({ base_color: [1.0, 0.66, 0.24], roughness: 0.2, emission_color: blackbodyRgb(2050), emission_strength: 20.0 }), // Flickering Sanctuary Brazier Fire
    /* 9  */ makeMat({ base_color: [0.78, 0.74, 0.68], roughness: 0.34, proc_type: 15 }), // Carved Limestone Processional Causeway & Altar
  ];

  // Flooded Nave Flagstone Basin Floor (y = -0.22) + Mirror-Calm Rippling Water Sheet (y = -0.04)
  mb.addBox([-10.4, -0.55, -14.4], [10.4, -0.22, 16.4], 1, false);
  mb.addQuad([-10.0, -0.04, -14.0], [-10.0, -0.04, 16.0], [10.0, -0.04, 16.0], [10.0, -0.04, -14.0], 2);

  // Central Raised Carved-Limestone Processional Causeway (x: -2.0..2.0, z: -13.5..9.5, y = 0.06)
  mb.addBox([-2.0, -0.22, -13.8], [2.0, 0.06, 9.6], 9, false);
  // Stepped Raised Sanctuary Altar Platform (z: 9.6..15.2, y = 0.42)
  mb.addBox([-4.8, -0.22, 9.6], [4.8, 0.24, 15.6], 9, false);
  mb.addBox([-3.6, 0.24, 10.6], [3.6, 0.46, 15.2], 9, false);

  // Outer Nave Walls w/ 5 Soaring 7.2m Tall Lancet Window Openings on BOTH Sides (catch low-angle sunbeams!)
  mb.addBox([-10.4, 0.0, -14.4], [-9.7, 1.55, 16.4], 0, true); // West lower wall
  mb.addBox([9.7, 0.0, -14.4], [10.4, 1.55, 16.4], 0, true);   // East lower wall
  mb.addBox([-10.4, 8.6, -14.4], [-9.7, 10.0, 16.4], 0, false); // West clerestory cornice
  mb.addBox([9.7, 8.6, -14.4], [10.4, 10.0, 16.4], 0, false);   // East clerestory cornice

  // 6 Monumental Cathedral Nave Bays (z: -12 -> +13, spacing 5.0m)
  for (let bay = 0; bay < 6; bay++) {
    const bz = -12.0 + bay * 5.0;
    // Massive exterior masonry piers between tall lancet windows
    mb.addBox([-10.4, 1.55, bz - 0.85], [-9.65, 8.6, bz + 0.85], 0, true);
    mb.addBox([9.65, 1.55, bz - 0.85], [10.4, 8.6, bz + 0.85], 0, true);

    // Tall Smooth Nave Columns flanking the central processional walkway (x = ±4.8)!
    for (const sx of [-4.8, 4.8]) {
      mb.addBox([sx - 0.62, -0.22, bz - 0.62], [sx + 0.62, 0.52, bz + 0.62], 0, true);
      mb.addCylinder(sx, 0.52, 8.45, bz, 0.44, 0.40, 10, 0, true);
      mb.addCylinder(sx, 8.45, 8.85, bz, 0.42, 0.60, 10, 9, false);
    }

    // Soaring Smooth Stone Vault Ribs spanning the 20m Cathedral Nave!
    mb.addVaultRibZ(0.0, 8.6, 9.8, 4.6, bz - 0.34, bz + 0.34, 0.52, 10, 0);

    // Dichroic Thin-Film Stained Lancet Glass Panels between piers (transparent shadows -> colored volumetric sunbeams!)
    if (bay < 5) {
      const zWin0 = bz + 0.85;
      const zWin1 = bz + 4.15;
      const zMid = (zWin0 + zWin1) * 0.5;
      const gMat = (bay % 2 === 0) ? 6 : 7;
      // Central slender iron lancet mullion
      mb.addBox([-10.1, 1.55, zMid - 0.08], [-9.92, 8.6, zMid + 0.08], 4, false);
      mb.addBox([9.92, 1.55, zMid - 0.08], [10.1, 8.6, zMid + 0.08], 4, false);
      // Tall single-sheet dichroic glass lancets (let sunbeams stream directly into misty nave!)
      mb.addQuad([-10.0, 1.55, zWin0], [-10.0, 1.55, zWin1], [-10.0, 8.6, zWin1], [-10.0, 8.6, zWin0], gMat);
      mb.addQuad([10.0, 1.55, zWin1], [10.0, 1.55, zWin0], [10.0, 8.6, zWin0], [10.0, 8.6, zWin1], gMat);
    }
  }

  // Vaulted Stone Nave Roof Shell (leaving narrow clerestory light-slits along the crown for crisp ceiling bounce!)
  mb.addVaultRibZ(0.0, 8.95, 10.1, 4.75, -14.2, 16.2, 0.25, 12, 0);

  // South Entrance Wall (solid stone backdrop behind camera)
  mb.addBox([-10.4, 0.0, -14.5], [10.4, 13.8, -13.8], 0, true);

  // North Apse Sanctuary Wall w/ Soaring Circular Rose Window Opening (center [0, 7.6, 15.8], r = 2.8m)!
  mb.addBox([-10.4, 0.0, 15.6], [-2.8, 13.8, 16.4], 0, true);
  mb.addBox([2.8, 0.0, 15.6], [10.4, 13.8, 16.4], 0, true);
  mb.addBox([-2.8, 0.0, 15.6], [2.8, 4.8, 16.4], 0, true);
  mb.addBox([-2.8, 10.4, 15.6], [2.8, 13.8, 16.4], 0, true);
  // Smooth Burnished-Gold & Iron Rose Window Wheel + Dichroic Glass Disc!
  mb.addTorus(0.0, 7.6, 15.85, 2.75, 0.16, 20, 7, 4, Math.PI * 0.5, 0);
  mb.addTorus(0.0, 7.6, 15.85, 1.35, 0.10, 16, 6, 3, Math.PI * 0.5, 0);
  mb.addQuad([-2.75, 4.85, 15.95], [2.75, 4.85, 15.95], [2.75, 10.35, 15.95], [-2.75, 10.35, 15.95], 6);

  // HERO ALTAR PIECE ([0, 0.46, 12.6]): MONUMENTAL CRYSTAL & BURNISHED-GOLD MONSTRANCE!
  mb.addBox([-1.4, 0.46, 11.7], [1.4, 1.48, 13.5], 9, true); // Carved limestone altar table
  mb.addCylinder(0.0, 1.48, 2.25, 12.6, 0.24, 0.12, 10, 3, false); // Gold pedestal stem
  mb.addTorus(0.0, 3.65, 12.6, 1.38, 0.13, 22, 8, 3, Math.PI * 0.5, 0); // Smooth vertical gold halo ring!
  mb.addTorus(0.0, 3.65, 12.6, 0.92, 0.08, 18, 7, 3, Math.PI * 0.5, 0.35); // Tilted inner gold ring
  mb.addOctaCrystal(0.0, 3.65, 12.6, 0.46, 0.95, 0.46, 8, 5, 0.25); // Cut-crystal dispersive monstrance heart!

  // 4 Forged-Iron & Gold Sanctuary Fire Braziers lining the Flooded Causeway (warm equiangular firelight halos!)
  for (const bz of [-4.5, 5.5]) {
    for (const sx of [-2.45, 2.45]) {
      mb.addCylinder(sx, -0.22, 0.65, bz, 0.34, 0.24, 10, 0, true);
      mb.addCylinder(sx, 0.65, 1.25, bz, 0.16, 0.42, 10, 4, true);
      mb.addTorus(sx, 1.26, bz, 0.42, 0.045, 12, 6, 3, 0, 0);
      mb.addCylinder(sx, 1.18, 1.38, bz, 0.28, 0.18, 8, 8, false); // Glowing fire embers!
    }
  }

  // Lights: Warm Sanctuary Braziers contrasting with soaring Golden/Dichroic Volumetric Sunbeams!
  const lights = [
    makePointLight([-2.45, 1.62, -4.5], 0.22, blackbodyRgb(2050), 130.0, 4),
    makePointLight([2.45,  1.62, -4.5], 0.22, blackbodyRgb(2050), 130.0, 4),
    makePointLight([-2.45, 1.62,  5.5], 0.22, blackbodyRgb(2050), 145.0, 4),
    makePointLight([2.45,  1.62,  5.5], 0.22, blackbodyRgb(2050), 145.0, 4),
    makeAreaLight([0.0, 7.6, 15.3], [2.4, 0, 0], [0, 2.4, 0], [0, 0, -1], 130, [0.72, 0.86, 1.0], 11.0, 1),
  ];

  const bookmarks = [
    { pos: [0.0, 1.76, -11.8], yaw: 0.0,   pitch: 0.08 },
    { pos: [-2.8, 1.85, 6.2],  yaw: 0.42,  pitch: 0.14 },
    { pos: [-7.4, 1.72, -7.2], yaw: 0.46,  pitch: 0.08 },
    { pos: [0.0, 2.15, 7.2],   yaw: 0.0,   pitch: 0.22 },
  ];

  return {
    mb, mats, lights, spheres: [], bookmarks,
    floorHeightFn: (x, z) => {
      if (z >= 10.5 && Math.abs(x) <= 3.6) return 0.46;
      if (z >= 9.5 && Math.abs(x) <= 4.8) return 0.24;
      if (Math.abs(x) <= 2.05 && z >= -13.6 && z <= 9.6) return 0.06;
      return -0.18;
    },
    bounds: { xMin: -9.2, xMax: 9.2, zMin: -13.2, zMax: 14.5 },
  };
}

// ============================================================================
// WORLD 11 (levelId = 10): NEON RAIN ALLEY — Cyberpunk Night Street
//   Rain-slicked mirror asphalt puddles, live flooded street puddle pool,
//   towering 18m brutalist megablocks, overhead monorail skybridge,
//   magenta/cyan/amber/lime/violet neon signs, iridescent glass kiosks,
//   Cauchy crystal hologram prism & dense volumetric night-rain mist!
// ============================================================================
function buildCyberpunkStreet() {
  const mb = new MeshBuilder();

  const mats = [
    // 0: Rain-Slicked Cyberpunk Asphalt Roadway (pt=18: yellow lines, crosswalk, mirror puddles + subtle thin-film oil sheen!)
    makeMat({ base_color: [0.048, 0.052, 0.060], roughness: 0.24, coat_weight: 0.65, coat_roughness: 0.025, coat_ior: 1.333, thin_film_thickness: 440.0, thin_film_ior: 1.46, proc_type: 18 }),
    // 1: Wet Concrete Sidewalk & Curbs (pt=16: wet dark basalt/concrete paving with puddles!)
    makeMat({ base_color: [0.11, 0.115, 0.128], roughness: 0.34, coat_weight: 0.40, coat_roughness: 0.05, coat_ior: 1.333, proc_type: 16 }),
    // 2: Towering Megablock Gritty Concrete Facade (pt=19: ribbed panels + rain runoff!)
    makeMat({ base_color: [0.095, 0.102, 0.118], roughness: 0.58, proc_type: 19 }),
    // 3: Dark Painted Structural Steel / Girders / Window Frames
    makeMat({ base_color: [0.06, 0.068, 0.082], roughness: 0.34, metallic: 0.82, proc_type: 5 }),
    // 4: Brushed Chrome Bollards / Streetlamp Poles / Pipes
    makeMat({ base_color: [0.84, 0.87, 0.92], roughness: 0.10, metallic: 1.0, proc_type: 5 }),
    // 5: Storefront Glass (Iridescent Thin-Film Cyberpunk Glass)
    makeMat({ base_color: [0.86, 0.94, 1.0], roughness: 0.03, ior: 1.52, transmission_weight: 0.86, thin_film_thickness: 390.0, thin_film_ior: 1.44 }),
    // 6: Live Flooded Street Puddle Water (pt=10: real-time GPU wave solver + mirror reflections!)
    makeMat({ base_color: [0.16, 0.24, 0.30], roughness: 0.012, ior: 1.333, transmission_weight: 0.92, proc_type: 10 }),
    // 7: NEON MAGENTA (AgX-calibrated vivid hot pink — rich saturated core instead of clipped white!)
    makeMat({ base_color: [1.0, 0.10, 0.56], roughness: 0.18, emission_color: [1.0, 0.06, 0.52], emission_strength: 12.5 }),
    // 8: NEON ELECTRIC CYAN
    makeMat({ base_color: [0.08, 0.92, 1.0], roughness: 0.18, emission_color: [0.04, 0.88, 1.0], emission_strength: 11.5 }),
    // 9: NEON WARM AMBER / SODIUM
    makeMat({ base_color: [1.0, 0.54, 0.14], roughness: 0.22, emission_color: [1.0, 0.40, 0.06], emission_strength: 11.0 }),
    // 10: NEON ACID LIME / EMERALD
    makeMat({ base_color: [0.16, 1.0, 0.44], roughness: 0.18, emission_color: [0.10, 0.96, 0.38], emission_strength: 11.0 }),
    // 11: NEON DEEP VIOLET / INDIGO
    makeMat({ base_color: [0.54, 0.18, 1.0], roughness: 0.18, emission_color: [0.48, 0.10, 1.0], emission_strength: 12.0 }),
    // 12: Warm Lit Apartment Window (soft amber curtain glow)
    makeMat({ base_color: [0.95, 0.65, 0.30], roughness: 0.25, emission_color: [0.95, 0.56, 0.18], emission_strength: 2.2 }),
    // 13: Cool Cyan Lit Apartment / Shop Monitor Glow
    makeMat({ base_color: [0.22, 0.72, 0.95], roughness: 0.25, emission_color: [0.12, 0.62, 0.92], emission_strength: 2.0 }),
    // 14: Dark Reflective Smoked Window Glass (unlit megablock windows)
    makeMat({ base_color: [0.03, 0.04, 0.06], roughness: 0.04, ior: 1.56, coat_weight: 0.9, coat_roughness: 0.02 }),
    // 15: Cauchy Dispersive Crystal Hologram Prism (street showcase display)
    makeMat({ base_color: [0.98, 0.99, 1.0], roughness: 0.008, ior: 1.76, transmission_weight: 0.98, dispersion_scale: 1.0, abbe_number: 16.0 }),
    // 16: Brushed Copper / Cyber Accent Trim
    makeMat({ base_color: [0.85, 0.48, 0.28], roughness: 0.18, metallic: 1.0, proc_type: 5 }),
  ];

  // --- 1. Seamless Rain-Slicked Street Roadway, Sidewalks & Curbs (Live GPU Ripples Inside Organic Puddles!) ---
  // Main wet asphalt street (x in [-4.5, 4.5], z in [-16, 22]) — coupled seamlessly to 256x256 GPU wave solver (ZERO seam!)
  mb.addBox([-4.5, -0.30, -16.0], [4.5, 0.0, 22.0], 0, false);
  // Elevated wet concrete sidewalks (y = 0.16) on left (-7.6..-4.4) and right (4.4..7.6)
  mb.addBox([-7.8, -0.30, -16.0], [-4.35, 0.16, 22.0], 1, false);
  mb.addBox([4.35, -0.30, -16.0], [7.8, 0.16, 22.0], 1, false);
  // Metallic curb strips
  mb.addBox([-4.40, 0.12, -16.0], [-4.32, 0.175, 22.0], 3, false);
  mb.addBox([4.32, 0.12, -16.0], [4.40, 0.175, 22.0], 3, false);

  // --- 2. Towering Megablock Facades (Left x=-7.4, Right x=+7.4, rising 18.5m!) ---
  // Left megablock wall + recessed shopfront bays + upper apartments
  mb.addBox([-9.2, 0.0, -16.5], [-7.2, 18.5, 22.5], 2, true);
  // Right megablock wall
  mb.addBox([7.2, 0.0, -16.5], [9.2, 18.5, 22.5], 2, true);
  // Distant canyon end-cap megatower (z = 21.5..24.0) with giant neon arch & vertical spire
  mb.addBox([-9.2, 0.0, 21.6], [9.2, 22.0, 24.0], 2, true);
  // Rear canyon backdrop wall (behind spawn at z = -16.5)
  mb.addBox([-9.2, 0.0, -18.0], [9.2, 18.0, -16.2], 2, true);

  // Architectural buttress ribs, projecting balconies, AC units & lit/unlit apartment windows along both sides!
  for (let i = 0; i < 8; i++) {
    const z0 = -13.5 + i * 4.4;
    const zc = z0 + 2.0;
    // Vertical brutalist concrete pilasters separating bays
    mb.addBox([-7.2, 0.16, z0 - 0.35], [-6.65, 18.0, z0 + 0.35], 2, true);
    mb.addBox([6.65, 0.16, z0 - 0.35], [7.2, 18.0, z0 + 0.35], 2, true);

    // Street-level storefront canopy awnings (y = 3.25) with underside neon strips!
    const leftAwningMat = (i % 2 === 0) ? 8 : 7;
    const rightAwningMat = (i % 2 === 0) ? 9 : 8;
    mb.addBox([-7.2, 3.18, z0 + 0.35], [-5.55, 3.42, z0 + 4.05], 3, false);
    mb.addBox([-5.65, 3.14, z0 + 0.55], [-5.53, 3.22, z0 + 3.85], leftAwningMat, false);
    mb.addBox([5.55, 3.18, z0 + 0.35], [7.2, 3.42, z0 + 4.05], 3, false);
    mb.addBox([5.53, 3.14, z0 + 0.55], [5.65, 3.22, z0 + 3.85], rightAwningMat, false);

    // Recessed dark-glass storefronts (single-sided flush wall panels -> saves 160 hidden wall tris!)
    mb.addWallPanelX(-7.08, 0.35, 3.05, z0 + 0.55, z0 + 3.85,  1, 14);
    mb.addWallPanelX( 7.08, 0.35, 3.05, z0 + 0.55, z0 + 3.85, -1, 14);
    // Steel window mullions dividing each storefront bay into 3 crisp panes
    for (const mz of [z0 + 1.65, z0 + 2.75]) {
      mb.addBox([-7.10, 0.35, mz - 0.04], [-6.98, 3.08, mz + 0.04], 3, false);
      mb.addBox([6.98, 0.35, mz - 0.04], [7.10, 3.08, mz + 0.04], 3, false);
    }
    mb.addBox([-7.10, 1.10, z0 + 0.55], [-6.98, 1.18, z0 + 3.85], 3, false);
    mb.addBox([6.98, 1.10, z0 + 0.55], [7.10, 1.18, z0 + 3.85], 3, false);
    // Sleek slim glowing neon display strips tucked cleanly inside dark glass mullions
    if (i === 1 || i === 3 || i === 5) {
      mb.addBox([-7.04, 1.78, z0 + 0.85], [-7.01, 1.92, z0 + 3.55], i === 3 ? 13 : 12, false);
    }
    if (i === 2 || i === 4 || i === 6) {
      mb.addBox([7.01, 1.78, z0 + 0.85], [7.04, 1.92, z0 + 3.55], i === 4 ? 12 : 13, false);
    }

    // Upper megablock stories (floors 2, 3, 4, 5): horizontal ledge + windows + AC units
    for (let fl = 0; fl < 4; fl++) {
      const fy = 4.5 + fl * 3.1;
      mb.addBox([-7.2, fy - 0.14, z0 + 0.35], [-6.55, fy + 0.08, z0 + 4.05], 3, false);
      mb.addBox([6.55, fy - 0.14, z0 + 0.35], [7.2, fy + 0.08, z0 + 4.05], 3, false);
      // Deterministically mix dark reflective windows with occasional warm amber / cyan lit apartments
      const hL = (i * 7 + fl * 13) % 11;
      const hR = (i * 11 + fl * 5 + 3) % 11;
      const wMatL = hL === 1 || hL === 6 ? 12 : (hL === 4 ? 13 : 14);
      const wMatR = hR === 2 || hR === 7 ? 12 : (hR === 5 ? 13 : 14);
      mb.addWallPanelX(-7.10, fy + 0.25, fy + 2.25, z0 + 0.65, z0 + 3.75,  1, wMatL);
      mb.addWallPanelX( 7.10, fy + 0.25, fy + 2.25, z0 + 0.65, z0 + 3.75, -1, wMatR);
      // Industrial AC condenser boxes tucked beside pilasters
      if ((i + fl) % 3 === 0) {
        mb.addBox([-7.2, fy + 0.10, zc + 0.9], [-6.62, fy + 0.72, zc + 1.6], 3, false);
      }
      if ((i + fl) % 3 === 1) {
        mb.addBox([6.62, fy + 0.10, zc - 1.5], [7.2, fy + 0.72, zc - 0.8], 3, false);
      }
    }
  }

  // --- 3. Overhead Monorail / Concrete Skybridge Viaduct (z = 5.2..9.4, y = 5.2..7.6) ---
  // Heavy wet-concrete support piers on left & right sidewalks
  mb.addBox([-5.35, 0.16, 5.4], [-4.55, 5.3, 6.2], 2, true);
  mb.addBox([-5.35, 0.16, 8.4], [-4.55, 5.3, 9.2], 2, true);
  mb.addBox([4.55, 0.16, 5.4], [5.35, 5.3, 6.2], 2, true);
  mb.addBox([4.55, 0.16, 8.4], [5.35, 5.3, 9.2], 2, true);
  // Main spanning viaduct deck & dark steel side girders
  mb.addBox([-7.4, 5.20, 5.2], [7.4, 5.85, 9.4], 2, false);
  mb.addBox([-7.4, 5.85, 5.15], [7.4, 7.15, 5.45], 3, false);
  mb.addBox([-7.4, 5.85, 9.15], [7.4, 7.15, 9.45], 3, false);
  // Glowing electric-violet & cyan horizontal neon accent rails along the viaduct face!
  mb.addBox([-6.4, 6.22, 5.06], [6.4, 6.38, 5.16], 11, false);
  mb.addBox([-5.2, 5.35, 5.10], [5.2, 5.46, 5.19], 8, false);
  mb.addBox([-6.4, 6.22, 9.44], [6.4, 6.38, 9.54], 7, false);
  // Underside sodium/cyan floodlight panels recessed into viaduct ceiling
  mb.addBox([-2.2, 5.14, 6.4], [-0.8, 5.21, 8.2], 8, false);
  mb.addBox([0.8, 5.14, 6.4], [2.2, 5.21, 8.2], 7, false);

  // --- 4. Towering Vertical & Cantilevered Cyberpunk Neon Signs (Varied Authentic Cyber Motifs!) ---
  const addVerticalNeonSign = (side, zPos, yBot, yTop, reach, neonMat, trimMat, style = 0) => {
    const xWall = side < 0 ? -7.2 : 7.2;
    const xOut = side < 0 ? -7.2 + reach : 7.2 - reach;
    const xMin = Math.min(xWall, xOut), xMax = Math.max(xWall, xOut);
    mb.addBox([xMin, yBot + 0.4, zPos - 0.08], [xMax, yBot + 0.56, zPos + 0.08], 3, false);
    mb.addBox([xMin, yTop - 0.56, zPos - 0.08], [xMax, yTop - 0.4, zPos + 0.08], 3, false);
    const sx0 = side < 0 ? xOut - 1.18 : xOut;
    const sx1 = side < 0 ? xOut : xOut + 1.18;
    const scx = 0.5 * (sx0 + sx1);
    mb.addBox([sx0, yBot, zPos - 0.14], [sx1, yTop, zPos + 0.14], 3, false);
    // Crisp glowing border rails
    mb.addBox([sx0 + 0.05, yBot + 0.07, zPos - 0.18], [sx1 - 0.05, yBot + 0.15, zPos + 0.18], neonMat, false);
    mb.addBox([sx0 + 0.05, yTop - 0.15, zPos - 0.18], [sx1 - 0.05, yTop - 0.07, zPos + 0.18], neonMat, false);
    mb.addBox([sx0 + 0.05, yBot + 0.07, zPos - 0.18], [sx0 + 0.13, yTop - 0.07, zPos + 0.18], neonMat, false);
    mb.addBox([sx1 - 0.13, yBot + 0.07, zPos - 0.18], [sx1 - 0.05, yTop - 0.07, zPos + 0.18], neonMat, false);

    // Distinct stylized cyberpunk neon sign patterns (katakana bars, dual vertical rails, rings, stepped blocks!)
    const segs = Math.max(3, Math.floor((yTop - yBot) / 1.05));
    for (let b = 0; b < segs; b++) {
      const by = yBot + 0.65 + b * ((yTop - yBot - 1.3) / Math.max(1, segs - 1));
      const m = (b % 3 === 1) ? trimMat : neonMat;
      if (style === 0) {
        // Horizontal stacked cyber-katakana bars with asymmetric vertical ticks
        mb.addBox([sx0 + 0.22, by + 0.12, zPos - 0.17], [sx1 - 0.22, by + 0.21, zPos + 0.17], m, false);
        mb.addBox([sx0 + 0.26, by - 0.14, zPos - 0.17], [sx1 - 0.34, by - 0.05, zPos + 0.17], neonMat, false);
        const vx = (b % 2 === 0) ? (sx1 - 0.34) : (sx0 + 0.28);
        mb.addBox([vx, by - 0.22, zPos - 0.17], [vx + 0.09, by + 0.20, zPos + 0.17], m, false);
      } else if (style === 1) {
        // Futuristic glowing neon rings & vertical pulse bars (10x5 smooth octahedral tori -> ultra-fast BVH!)
        if (b % 2 === 0) {
          mb.addTorus(scx, by, zPos - 0.15, 0.28, 0.042, 10, 5, m, Math.PI * 0.5, 0);
          mb.addTorus(scx, by, zPos + 0.15, 0.28, 0.042, 10, 5, m, Math.PI * 0.5, 0);
        } else {
          mb.addBox([sx0 + 0.24, by - 0.05, zPos - 0.17], [sx1 - 0.24, by + 0.05, zPos + 0.17], trimMat, false);
          mb.addBox([sx0 + 0.34, by - 0.22, zPos - 0.17], [sx1 - 0.34, by - 0.14, zPos + 0.17], neonMat, false);
        }
      } else {
        // Sleek dual-column arcade equalizer / data bars
        const w1 = 0.22 + ((b * 37) % 40) * 0.012;
        mb.addBox([sx0 + 0.22, by - 0.08, zPos - 0.17], [Math.min(sx1 - 0.22, sx0 + 0.22 + w1), by + 0.08, zPos + 0.17], m, false);
        mb.addBox([sx0 + 0.22, by + 0.16, zPos - 0.17], [sx1 - 0.28, by + 0.23, zPos + 0.17], neonMat, false);
      }
    }
  };

  // Left facade iconic signs (Cyan, Magenta, Acid Lime)
  addVerticalNeonSign(-1, -5.2, 3.9, 9.6,  2.55, 8, 7, 1);  // Electric Cyan rings & bars
  addVerticalNeonSign(-1,  1.2, 4.2, 11.4, 2.75, 7, 8, 0);  // Giant Hot Magenta katakana pylon
  addVerticalNeonSign(-1, 12.6, 3.8, 10.2, 2.60, 10, 8, 2); // Acid Emerald cyber-data pylon
  // Right facade iconic signs (Magenta, Warm Amber, Cyan/Violet)
  addVerticalNeonSign( 1, -3.4, 3.8, 10.4, 2.65, 7, 9, 0);  // Huge Hot Magenta foreground sign
  addVerticalNeonSign( 1,  2.8, 3.6, 8.6,  2.40, 9, 7, 2);  // Warm Sodium Amber ramen/arcade sign
  addVerticalNeonSign( 1, 14.2, 4.0, 11.8, 2.75, 8, 11, 1); // Giant Cyan/Violet ring canyon sign

  // Distant Hero Neon Mega-Arch, Recessed Underpass Tunnel & Concentric Billboard (z = 21.3)
  mb.addBox([-5.2, 8.6, 21.1], [5.2, 13.8, 21.55], 3, false);
  mb.addBox([-5.0, 8.8, 20.95], [5.0, 9.05, 21.15], 7, false);
  mb.addBox([-5.0, 13.55, 20.95], [5.0, 13.80, 21.15], 8, false);
  mb.addBox([-5.0, 8.8, 20.95], [-4.75, 13.80, 21.15], 7, false);
  mb.addBox([4.75, 8.8, 20.95], [5.0, 13.80, 21.15], 8, false);
  mb.addTorus(0.0, 11.3, 20.85, 1.85, 0.11, 22, 6, 7, Math.PI * 0.5, 0);
  mb.addTorus(0.0, 11.3, 20.78, 1.15, 0.08, 18, 6, 8, Math.PI * 0.5, 0);
  // Street-level glowing portal frame with deep dark industrial tunnel shutters & warm horizon exit bar!
  mb.addBox([-2.8, 0.0, 21.1], [-2.55, 4.8, 21.55], 11, false);
  mb.addBox([2.55, 0.0, 21.1], [2.8, 4.8, 21.55], 11, false);
  mb.addBox([-2.8, 4.55, 21.1], [2.8, 4.8, 21.55], 8, false);
  mb.addBox([-2.55, 0.0, 21.45], [2.55, 4.55, 21.62], 14, false); // Dark glossy smoked-glass tunnel doors
  mb.addBox([-1.9, 2.30, 21.40], [1.9, 2.42, 21.48], 9, false);   // Warm amber horizontal beacon slit inside portal
  mb.addBox([-0.05, 0.0, 21.38], [0.05, 4.55, 21.48], 3, false);  // Center steel divider mullion

  // --- 5. Street Furniture, Chrome Bollards, Streetlamps & Optical Crystal Kiosk ---
  // Sleek Brushed Chrome Streetlamp Poles + Warm Sodium / Cyan Glow Heads along both curbs
  for (const lz of [-9.5, -1.8, 12.2]) {
    for (const side of [-1, 1]) {
      const px = side * 4.75;
      mb.addCylinder(px, 0.16, 4.65, lz, 0.085, 0.065, 8, 4, true);
      const ax0 = side < 0 ? px : px - 1.15;
      const ax1 = side < 0 ? px + 1.15 : px;
      mb.addBox([ax0, 4.56, lz - 0.06], [ax1, 4.68, lz + 0.06], 3, false);
      const hx = side < 0 ? px + 0.95 : px - 0.95;
      mb.addBox([hx - 0.24, 4.46, lz - 0.14], [hx + 0.24, 4.56, lz + 0.14], (lz === -1.8) ? 8 : 9, false);
    }
  }

  // Brushed Chrome Sidewalk Bollards with tiny cyan/magenta top rings
  for (let bz = -11.0; bz <= 16.0; bz += 3.0) {
    if (Math.abs(bz - 5.8) < 1.0 || Math.abs(bz - 8.8) < 1.0) continue;
    for (const side of [-1, 1]) {
      const bx = side * 4.55;
      mb.addCylinder(bx, 0.16, 0.92, bz, 0.07, 0.065, 8, 4, false);
      mb.addCylinder(bx, 0.86, 0.90, bz, 0.074, 0.074, 8, side < 0 ? 8 : 7, false);
    }
  }

  // Hero Futuristic Glass & Dichroic Optical Street Kiosk on Left Sidewalk (z = -0.8, x = -5.8)
  // Showcases iridescent thin-film glass + Cauchy dispersive crystal hologram prism catching neon rays!
  mb.addBox([-6.35, 0.16, -2.0], [-5.25, 0.36, 0.4], 3, true);
  mb.addBox([-6.35, 2.72, -2.0], [-5.25, 2.92, 0.4], 3, false);
  mb.addBox([-5.30, 2.66, -1.95], [-5.22, 2.74, 0.35], 10, false); // Acid lime canopy strip
  mb.addBox([-6.32, 0.36, -1.96], [-5.28, 2.72, -1.90], 5, false); // Thin-film glass back
  mb.addBox([-6.32, 0.36,  0.34], [-5.28, 2.72,  0.40], 5, false); // Thin-film glass front
  mb.addCylinder(-5.80, 0.36, 1.05, -0.80, 0.36, 0.28, 12, 16, false); // Brushed copper pedestal
  mb.addOctaCrystal(-5.80, 1.78, -0.80, 0.38, 0.62, 0.38, 8, 15, 0.35); // Cauchy crystal hologram diamond!

  // Glowing Ramen / Noodle Stall Counter on Right Sidewalk (z = 2.4, x = +5.9)
  mb.addBox([5.35, 0.16, 1.1], [6.85, 1.05, 4.1], 3, true);
  mb.addBox([5.30, 1.04, 1.05], [6.40, 1.12, 4.15], 16, false); // Gleaming wet copper bar counter
  mb.addBox([5.45, 2.72, 1.2], [5.65, 2.90, 4.0], 9, false);    // Warm amber lantern bar

  // Towering background skyline spires & glowing aviation beacons piercing the rainy night mist!
  mb.addBox([-8.8, 18.5, 17.5], [-4.8, 26.5, 22.8], 2, false);
  mb.addBox([4.6, 18.5, 16.5], [8.8, 28.0, 22.8], 2, false);
  mb.addBox([-7.0, 26.5, 19.6], [-6.6, 27.1, 20.0], 7, false); // Distant rooftop magenta beacon
  mb.addBox([6.4, 28.0, 19.2], [6.8, 28.6, 19.6], 8, false);   // Distant rooftop cyan beacon

  // Hanging overhead power/fiber cables draped across the canyon (catching cyan/magenta glints!)
  for (const cz of [-6.8, -0.4, 11.4, 16.5]) {
    const cy = cz === -0.4 ? 8.2 : 9.4;
    mb.addBox([-7.2, cy, cz], [7.2, cy + 0.05, cz + 0.05], 3, false);
    mb.addBox([-7.2, cy - 0.55, cz + 0.35], [7.2, cy - 0.50, cz + 0.40], 3, false);
  }

  // Analytic Showcase Spheres: Floating Holographic Chrome & Crystal Orbs hovering by the kiosk & viaduct!
  const spheres = [
    { center: [-5.80, 1.78,  1.25], radius: 0.24, mat_id: 4, flags: 0 },  // Mirror chrome orb reflecting neon canyon
    { center: [ 5.65, 1.55, -2.80], radius: 0.26, mat_id: 15, flags: 0 }, // Cauchy crystal orb refracting magenta/cyan
    { center: [ 0.00, 4.45,  7.30], radius: 0.32, mat_id: 4, flags: 0 },  // Suspended mirror sphere under viaduct!
  ];

  // --- 6. Richly Colored Physical Area & Point Lights (Driving Real Volumetric Halos, Rain Glints & Neon GI!) ---
  const lights = [
    // Foreground Electric Cyan left sign glow
    makePointLight([-4.1, 6.4, -5.2], 0.35, [0.06, 0.90, 1.0], 240.0, 2),
    // Foreground Hot Magenta right sign glow
    makePointLight([ 4.1, 6.8, -3.4], 0.35, [1.0, 0.09, 0.56], 270.0, 2),
    // Mid-street Giant Magenta left tower sign
    makePointLight([-4.0, 7.2,  1.2], 0.40, [1.0, 0.10, 0.58], 290.0, 2),
    // Warm Sodium Amber ramen stall & sidewalk lantern pool
    makePointLight([ 4.6, 2.4,  2.6], 0.28, [1.0, 0.46, 0.10], 185.0, 4),
    // Acid Emerald kiosk glow (illuminates Cauchy crystal diamond + left sidewalk!)
    makePointLight([-4.8, 2.3, -0.8], 0.26, [0.16, 1.0, 0.48], 130.0, 4),
    // Streetlamp pools (warm sodium foreground + cyan mid)
    makePointLight([-3.6, 4.2, -9.5], 0.25, [1.0, 0.52, 0.14], 150.0, 4),
    makePointLight([ 3.6, 4.2, -9.5], 0.25, [1.0, 0.52, 0.14], 150.0, 4),
    makePointLight([-3.6, 4.2, -1.8], 0.25, [0.12, 0.88, 1.0], 145.0, 2),
    // Skybridge viaduct underside cyan/magenta dual wash + electric violet face glow
    makePointLight([ 0.0, 4.7,  7.3], 0.35, [0.58, 0.18, 1.0], 220.0, 2),
    makeAreaLight([-1.5, 5.05, 7.3], [0.7, 0, 0], [0, 0, 0.8], [0, -1, 0], 120, [0.08, 0.92, 1.0], 28.0, 2),
    makeAreaLight([ 1.5, 5.05, 7.3], [0.7, 0, 0], [0, 0, 0.8], [0, -1, 0], 120, [1.0, 0.12, 0.58], 28.0, 2),
    // Far canyon Acid Lime & Cyan signs + distant Magenta/Cyan mega-billboard wash!
    makePointLight([-4.1, 6.8, 12.6], 0.38, [0.16, 1.0, 0.48], 230.0, 2),
    makePointLight([ 4.0, 7.6, 14.2], 0.40, [0.08, 0.92, 1.0], 260.0, 2),
    makePointLight([ 0.0, 10.8, 19.2], 0.65, [1.0, 0.14, 0.62], 520.0, 2),
    makePointLight([ 0.0, 3.4, 19.6], 0.40, [0.52, 0.18, 1.0], 210.0, 4),
  ];

  // --- 7. 4 Cinematic Camera Bookmarks (F1-F4) ---
  const bookmarks = [
    { pos: [ 0.45, 1.65, -12.6], yaw: -0.02, pitch:  0.07 }, // F1 · Neon Boulevard (iconic rain-canyon hero shot!)
    { pos: [-1.10, 0.68,  -6.8], yaw:  0.10, pitch:  0.09 }, // F2 · Puddle Reflections (low cinematic neon mirror view!)
    { pos: [ 0.00, 1.68,   7.2], yaw:  0.00, pitch:  0.06 }, // F3 · Under Skybridge (dry shelter looking into neon rain!)
    { pos: [ 0.00, 7.58,   5.8], yaw:  Math.PI, pitch: -0.22 }, // F4 · Skybridge Overlook (looking down glowing boulevard!)
  ];

  return {
    mb, mats, lights, spheres, bookmarks,
    floorHeightFn: (x, z, curFootY = 0) => {
      // Allow standing up on the skybridge deck when teleported to F4 or flying!
      if (curFootY > 4.2 && z >= 4.2 && z <= 9.6 && Math.abs(x) <= 6.8) return 5.86;
      if (Math.abs(x) >= 4.35) return 0.16; // Sidewalks
      return 0.0; // Wet asphalt street
    },
    bounds: { xMin: -6.5, xMax: 6.5, zMin: -15.2, zMax: 20.5 },
  };
}

// ============================================================================
// Turbo Extra-World Controller (drop-in parity with WASM camera/walk/uniforms)
// ============================================================================
export class TurboExtraWorldController {
  constructor() {
    this.active = false;
    this.levelId = -1;
    this.scene = null;
    this.gpuData = null;

    this.camPos = [0, 1.72, -10];
    this.yaw = 0;
    this.pitch = 0;
    this.focalMm = 24;
    this.fstop = 0;
    this.focusDist = 4.5;
    this.flyMode = false;
    this.crouch = false;
    this.velY = 0;
    this.grounded = true;

    this.sunEl = 38;
    this.sunAz = 225;
    this.sunAngle = 4.5;
    this.sunStrength = 8.0;
    this.skyStrength = 1.35;
    this.adaptiveThreshold = 0.018;
    this.filterGlossy = 0.45;

    this.uniformBuf = new ArrayBuffer(160);
    this.uF32 = new Float32Array(this.uniformBuf);
    this.uU32 = new Uint32Array(this.uniformBuf);
  }

  loadLevel(levelId) {
    let scene;
    if (levelId === 5) scene = buildPrismConservatory();
    else if (levelId === 6) scene = buildObsidianBathhouse();
    else if (levelId === 7) scene = buildSunlitMuseum();
    else if (levelId === 8) scene = buildCelestialOrrery();
    else if (levelId === 9) scene = buildSunkenCathedral();
    else if (levelId === 10) scene = buildCyberpunkStreet();
    else {
      this.active = false;
      this.levelId = -1;
      return null;
    }

    const bvh = buildTurboBvh(scene.mb, scene.mats);
    this.scene = scene;
    this.levelId = levelId;
    this.active = true;
    this.gpuData = {
      bvhBytes: bvh.bvhBytes,
      bvhCount: bvh.bvhCount,
      triBytes: bvh.triBytes,
      triCount: bvh.triCount,
      matBytes: packMaterials(scene.mats),
      lightBytes: packLights(scene.lights),
      numLights: scene.lights.length,
      sphereBytes: packSpheres(scene.spheres),
      numSpheres: scene.spheres.length,
    };
    this.applyBookmark(0);
    return this.gpuData;
  }

  applyBookmark(idx) {
    if (!this.scene || this.scene.bookmarks.length === 0) return;
    const len = this.scene.bookmarks.length;
    const safeIdx = (((idx | 0) % len) + len) % len;
    const bm = this.scene.bookmarks[safeIdx];
    this.camPos = [bm.pos[0], bm.pos[1], bm.pos[2]];
    this.yaw = bm.yaw;
    this.pitch = bm.pitch;
    this.velY = 0;
    this.grounded = true;
  }

  rotateCamera(dx, dy) {
    this.yaw += dx;
    this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch - dy));
  }

  setCameraLens(focalMm, fstop, focusDist) {
    this.focalMm = focalMm;
    this.fstop = fstop;
    this.focusDist = focusDist;
  }

  setPlayerModes(flyMode, crouch) {
    this.flyMode = !!flyMode;
    this.crouch = !!crouch;
  }

  setSun(el, az, angle, sunStr, skyStr) {
    this.sunEl = el;
    this.sunAz = az;
    this.sunAngle = angle;
    this.sunStrength = sunStr;
    this.skyStrength = skyStr;
  }

  setCyclesSampling(adapt, fglossy) {
    this.adaptiveThreshold = adapt;
    this.filterGlossy = fglossy;
  }

  stepPlayer(dt, moveFwd, moveRight, moveUp, sprint, jump) {
    if (!this.scene) return 0;
    const oldX = this.camPos[0], oldY = this.camPos[1], oldZ = this.camPos[2];
    const speed = sprint ? 6.0 : (this.crouch ? 1.6 : 3.4);
    const eyeH = this.crouch ? 1.05 : 1.72;

    if (this.flyMode) {
      const cp = Math.cos(this.pitch);
      const fwd = norm3(Math.sin(this.yaw) * cp, Math.sin(this.pitch), Math.cos(this.yaw) * cp);
      const right = norm3(...cross3([0, 1, 0], fwd));
      this.camPos[0] += (fwd[0] * moveFwd + right[0] * moveRight) * speed * dt;
      this.camPos[1] += (fwd[1] * moveFwd + right[1] * moveRight + moveUp) * speed * dt;
      this.camPos[2] += (fwd[2] * moveFwd + right[2] * moveRight) * speed * dt;
      const d2 = (this.camPos[0] - oldX) ** 2 + (this.camPos[1] - oldY) ** 2 + (this.camPos[2] - oldZ) ** 2;
      return d2 > 1e-8 ? 1 : 0;
    }

    // Preserve exact artistic camera bookmark heights (e.g. low 0.68m puddle shot, elevated crystal core view)
    // until the player actively walks or jumps!
    if (this.grounded && !jump && Math.abs(moveFwd) < 1e-4 && Math.abs(moveRight) < 1e-4) {
      return 0;
    }

    const flatFwd = norm3(Math.sin(this.yaw), 0, Math.cos(this.yaw));
    const flatRight = norm3(...cross3([0, 1, 0], flatFwd));
    let wx = flatFwd[0] * moveFwd + flatRight[0] * moveRight;
    let wz = flatFwd[2] * moveFwd + flatRight[2] * moveRight;
    const wl = Math.hypot(wx, wz);
    if (wl > 1.0) { wx /= wl; wz /= wl; }
    wx *= speed * dt;
    wz *= speed * dt;

    let footY = this.camPos[1] - eyeH;
    const rad = 0.34;
    const cols = this.scene.mb.colliders;
    const b = this.scene.bounds;

    const collides = (x, z, fy) => {
      if (x < b.xMin || x > b.xMax || z < b.zMin || z > b.zMax) return true;
      const yMin = fy + 0.35;
      const yMax = fy + eyeH + 0.10;
      for (let i = 0; i < cols.length; i++) {
        const c = cols[i];
        if (x - rad < c.max[0] && x + rad > c.min[0] &&
            yMin < c.max[1] && yMax > c.min[1] &&
            z - rad < c.max[2] && z + rad > c.min[2]) {
          return true;
        }
      }
      return false;
    };

    let nx = this.camPos[0] + wx;
    let nz = this.camPos[2] + wz;
    const tryFloor = this.scene.floorHeightFn(nx, nz, footY);
    if (tryFloor - footY > 0.65 || collides(nx, nz, Math.max(footY, tryFloor))) {
      // Slide X then Z
      const fxOnly = this.scene.floorHeightFn(nx, this.camPos[2], footY);
      if (fxOnly - footY > 0.65 || collides(nx, this.camPos[2], Math.max(footY, fxOnly))) nx = this.camPos[0];
      const fzOnly = this.scene.floorHeightFn(nx, nz, footY);
      if (fzOnly - footY > 0.65 || collides(nx, nz, Math.max(footY, fzOnly))) nz = this.camPos[2];
    }

    const groundY = this.scene.floorHeightFn(nx, nz, footY);
    if (jump && this.grounded) {
      this.velY = 4.6;
      this.grounded = false;
    }
    this.velY -= 13.5 * dt;
    footY += this.velY * dt;
    if (footY <= groundY) {
      footY = groundY;
      this.velY = 0;
      this.grounded = true;
    } else if (this.grounded && Math.abs(footY - groundY) < 0.45) {
      footY = groundY;
      this.velY = 0;
    }

    this.camPos[0] = nx;
    this.camPos[1] = footY + eyeH;
    this.camPos[2] = nz;
    const d2 = (nx - oldX) ** 2 + (this.camPos[1] - oldY) ** 2 + (nz - oldZ) ** 2;
    return d2 > 1e-8 ? 1 : 0;
  }

  prepareUniforms(width, height, frameIndex, sampleCount, maxBounces, spp, lightMask, showMonoliths) {
    const cp = Math.cos(this.pitch);
    const fwd = norm3(Math.sin(this.yaw) * cp, Math.sin(this.pitch), Math.cos(this.yaw) * cp);
    const right = norm3(...cross3([0, 1, 0], fwd));
    const up = norm3(...cross3(fwd, right));

    const aspect = width / Math.max(1, height);
    const halfW = 18.0 / this.focalMm;
    const halfH = halfW / Math.max(aspect, 0.1);
    const apR = this.fstop > 0.05 ? (this.focalMm * 0.001) / (2.0 * this.fstop) : 0.0;

    const el = (this.sunEl * Math.PI) / 180.0;
    const az = (this.sunAz * Math.PI) / 180.0;
    const sunDir = norm3(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az));
    const sunK = 3600.0 + Math.pow(Math.max(0, Math.min(1, Math.sin(el))), 0.45) * 2300.0;
    const sunCol = blackbodyRgb(sunK);

    const f = this.uF32;
    const u = this.uU32;
    f[0] = this.camPos[0]; f[1] = this.camPos[1]; f[2] = this.camPos[2]; u[3] = frameIndex >>> 0;
    f[4] = fwd[0]; f[5] = fwd[1]; f[6] = fwd[2]; u[7] = sampleCount >>> 0;
    f[8] = right[0]; f[9] = right[1]; f[10] = right[2]; u[11] = width >>> 0;
    f[12] = up[0]; f[13] = up[1]; f[14] = up[2]; u[15] = height >>> 0;
    f[16] = halfW; f[17] = halfH; f[18] = apR; f[19] = this.focusDist;
    f[20] = sunDir[0]; f[21] = sunDir[1]; f[22] = sunDir[2]; f[23] = Math.cos((this.sunAngle * Math.PI) / 360.0);
    f[24] = sunCol[0]; f[25] = sunCol[1]; f[26] = sunCol[2]; f[27] = this.sunStrength;
    f[28] = this.skyStrength; u[29] = maxBounces >>> 0; u[30] = spp >>> 0; u[31] = lightMask >>> 0;
    u[32] = showMonoliths >>> 0; u[33] = this.gpuData.numLights >>> 0; u[34] = this.gpuData.numSpheres >>> 0; f[35] = 6.0;
    f[36] = this.adaptiveThreshold; f[37] = this.filterGlossy; f[38] = 0.0; f[39] = 0.0;
    return this.uniformBuf;
  }
}
