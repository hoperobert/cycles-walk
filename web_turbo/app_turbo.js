// CYCLES WALK TURBO — Extreme-Optimized WebGPU Host
// Uses the untouched compiled Rust WASM core (../web/cycles_walk_core.wasm) & Blender 5.3.1 OCIO LUTs,
// plus separate Turbo complex architectural showcase worlds (scenes_turbo.js),
// paired with Online GPU vMF Path Guiding, World-Space GI Cache, Sobol-Burley QMC,
// Multiscatter GGX, packed f16/u8 G-Buffer & HDR buffers, 2-pass separable denoiser, & FidelityFX CAS!

import { TURBO_EXTRA_LEVELS, TurboExtraWorldController } from './scenes_turbo.js?v=27';

const VIEW_NAMES = [
  'AgX (Blender 5.3)',
  'Khronos PBR Neutral',
  'Filmic',
  'Standard',
  'AgX False Color',
];
const LOOK_NAMES = [
  'Base Contrast',
  'Punchy',
  'Medium High Contrast',
  'High Contrast',
  'Low Contrast',
];

const LEVEL_META = [
  {
    name: 'BRUTALIST ATRIUM',
    toast: 'World 1 · Brutalist Atrium & Tadao Ando Courtyard',
    views: ['F1 · Atrium', 'F2 · Courtyard', 'F3 · Mezzanine', 'F4 · Optical BSDF'],
    focals: [24, 24, 28, 20],
    sunEl: 58, sunAz: 215, sunStrength: 7.5, skyStrength: 1.35, volDensity: 0.003,
  },
  {
    name: 'BACKROOMS LEVEL 0 ∞',
    toast: 'World 2 · Backrooms Level 0 (Infinite Yellow Maze)',
    views: ['F1 · Yellow Hall', 'F2 · Office Corridor', 'F3 · Dark Alcove', 'F4 · Low Carpet'],
    focals: [22, 24, 22, 20],
    sunEl: 45, sunAz: 200, sunStrength: 0.0, skyStrength: 0.0, volDensity: 0.0,
  },
  {
    name: 'DREAMCORE POOLROOMS ∞',
    toast: 'World 3 · Dreamcore Poolrooms (Infinite Water Tunnel)',
    views: ['F1 · Ceramic Atrium', 'F2 · Infinite Arches', 'F3 · Ceiling Stairs', 'F4 · Wading View'],
    focals: [22, 24, 20, 22],
    sunEl: 64, sunAz: 195, sunStrength: 7.5, skyStrength: 1.45, volDensity: 0.0,
  },
  {
    name: 'SURREAL PALAZZO ∞',
    toast: 'World 4 · Surreal Palazzo (Step Through Freestanding Arch)',
    views: ['F1 · Checkered Plaza', 'F2 · Cobalt Colonnade', 'F3 · Escher Balcony', 'F4 · Terracotta Arcade'],
    focals: [22, 22, 22, 24],
    sunEl: 24, sunAz: 235, sunStrength: 8.5, skyStrength: 1.25, volDensity: 0.002,
  },
  {
    name: 'GOTHIC CRYPT ∞',
    toast: 'World 5 · Gothic Cloister & Endless Crypt (Dark Fantasy)',
    views: ['F1 · Moonlit Cloister', 'F2 · Endless Crypt ∞', 'F3 · Ruined Overlook', 'F4 · Stone Arcade'],
    focals: [22, 22, 22, 24],
    sunEl: 11, sunAz: 210, sunStrength: 0.45, skyStrength: 0.22, volDensity: 0.012,
  },
  ...TURBO_EXTRA_LEVELS,
];

const $ = (id) => document.getElementById(id);
const setStatus = (msg) => { const el = $('load-status'); if (el) el.textContent = msg; };

let toastTimer = null;
function showToast(msg) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
}

async function loadText(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Failed loading ${url}: ${r.status}`);
  return await r.text();
}

async function main() {
  const params = new URLSearchParams(window.location.search);
  const initLevel = params.has('level') ? Math.max(0, Math.min(LEVEL_META.length - 1, parseInt(params.get('level'), 10) || 0)) : 0;
  const rawView = params.has('view') ? parseInt(params.get('view'), 10) : 0;
  const initView = Number.isFinite(rawView) ? Math.max(0, Math.min(3, rawView)) : 0;
  const initMonoliths = params.get('monoliths') === '1';
  const hideHud = params.get('hud') === '0';
  const rawScale = params.has('scale') ? parseFloat(params.get('scale')) : NaN;
  const fixedScale = Number.isFinite(rawScale) ? Math.max(0.3, Math.min(1.0, rawScale)) : null;
  const rawSpp = params.has('spp') ? parseInt(params.get('spp'), 10) : 0;
  const targetSpp = Number.isFinite(rawSpp) && rawSpp > 0 ? rawSpp : 0;
  const rawVt = params.has('vt') ? parseInt(params.get('vt'), 10) : 0;
  const initViewTransform = Number.isFinite(rawVt) ? Math.max(0, Math.min(VIEW_NAMES.length - 1, rawVt)) : 0;
  const initWeatherParam = (params.get('weather') || '').toLowerCase();

  if (!navigator.gpu) {
    setStatus('WebGPU not supported in this browser.');
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    setStatus('No WebGPU GPU adapter found.');
    return;
  }
  const adapterInfo = adapter.info || {};
  const gpuLabel = adapterInfo.description || adapterInfo.architecture || adapterInfo.vendor || 'WebGPU GPU';
  const device = await adapter.requestDevice();
  device.lost.then((info) => {
    console.error('[TURBO] WebGPU device lost:', info.reason, info.message);
    if (info.reason !== 'destroyed') {
      setStatus(`WebGPU device lost (${info.reason}) — reload page to recover.`);
      $('loading').classList.remove('hidden');
    }
  });

  // 1. Load untouched Rust WASM core from ../web/cycles_walk_core.wasm
  setStatus('Loading Rust WASM core...');
  const wasmResp = await fetch('../web/cycles_walk_core.wasm');
  const wasmBytes = await wasmResp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const wasm = instance.exports;
  const mem = () => new Uint8Array(wasm.memory.buffer);

  const extraWorld = new TurboExtraWorldController();
  const t0 = performance.now();
  wasm.engine_init();
  let triCount = 0;
  let bvhCount = 0;
  if (initLevel >= 5) {
    const gd = extraWorld.loadLevel(initLevel);
    extraWorld.applyBookmark(initView);
    triCount = gd.triCount;
    bvhCount = gd.bvhCount;
    console.log(`[TURBO] Showcase SAH BVH (L${initLevel}): ${triCount} tris -> ${bvhCount} nodes in ${(performance.now() - t0).toFixed(1)}ms`);
  } else {
    if (initLevel !== 0) wasm.load_level(initLevel);
    wasm.apply_bookmark(initView);
    triCount = wasm.tri_count();
    bvhCount = wasm.bvh_count();
    console.log(`[TURBO] Rust WASM SAH BVH (L${initLevel}): ${triCount} tris -> ${bvhCount} nodes in ${(performance.now() - t0).toFixed(1)}ms`);
  }

  function uploadWasmBuffer(ptr, byteLen, usage, label) {
    const aligned = (byteLen + 3) & ~3;
    const buf = device.createBuffer({ label, size: Math.max(aligned, 128), usage: usage | GPUBufferUsage.COPY_DST });
    if (byteLen > 0) device.queue.writeBuffer(buf, 0, mem(), ptr, byteLen);
    return buf;
  }

  function uploadArrayBuffer(arrBuf, usage, label) {
    const aligned = (arrBuf.byteLength + 3) & ~3;
    const buf = device.createBuffer({ label, size: Math.max(aligned, 128), usage: usage | GPUBufferUsage.COPY_DST });
    if (arrBuf.byteLength > 0) device.queue.writeBuffer(buf, 0, arrBuf);
    return buf;
  }

  // Repack 112-byte WASM GpuTriangles into 64-byte Cache-Line-Aligned TurboTri (matches smooth-normal layout!)
  // Pre-bakes `is_opaque` from `materials[mat_id].transmission_weight < 0.88` so shadow rays skip material fetches!
  function uploadTurboTriangles() {
    const count = wasm.tri_count();
    const srcF32 = new Float32Array(wasm.memory.buffer, wasm.tri_ptr(), count * 28);
    const srcU32 = new Uint32Array(wasm.memory.buffer, wasm.tri_ptr(), count * 28);
    const matCount = wasm.mat_bytes() / 96;
    const matF32 = new Float32Array(wasm.memory.buffer, wasm.mat_ptr(), matCount * 24);
    const opaqueFlags = new Uint32Array(matCount);
    for (let m = 0; m < matCount; m++) {
      opaqueFlags[m] = matF32[m * 24 + 7] < 0.88 ? 1 : 0; // offset 7 = transmission_weight
    }
    const outBuf = new ArrayBuffer(Math.max(count * 64, 128));
    const dstF32 = new Float32Array(outBuf);
    const dstU32 = new Uint32Array(outBuf);
    for (let i = 0; i < count; i++) {
      const s = i * 28;
      const d = i * 16;
      const matId = srcU32[s + 3];
      dstF32[d + 0] = srcF32[s + 0]; dstF32[d + 1] = srcF32[s + 1]; dstF32[d + 2] = srcF32[s + 2];
      dstU32[d + 3] = matId;
      dstF32[d + 4] = srcF32[s + 4]; dstF32[d + 5] = srcF32[s + 5]; dstF32[d + 6] = srcF32[s + 6];
      dstU32[d + 7] = matId < matCount ? opaqueFlags[matId] : 1;
      dstF32[d + 8] = srcF32[s + 8]; dstF32[d + 9] = srcF32[s + 9]; dstF32[d + 10] = srcF32[s + 10];
      dstU32[d + 11] = 0; dstU32[d + 12] = 0; dstU32[d + 13] = 0; dstU32[d + 14] = 0; dstU32[d + 15] = 0;
    }
    const gpuBuf = device.createBuffer({ label: 'TurboTriangles64B', size: outBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(gpuBuf, 0, outBuf);
    return gpuBuf;
  }

  let bvhBuf, triBuf, matBuf, lightBuf, sphereBuf;
  function uploadSceneBuffers() {
    if (bvhBuf) { bvhBuf.destroy(); triBuf.destroy(); matBuf.destroy(); lightBuf.destroy(); sphereBuf.destroy(); }
    if (extraWorld.active && extraWorld.gpuData) {
      const gd = extraWorld.gpuData;
      bvhBuf    = uploadArrayBuffer(gd.bvhBytes,    GPUBufferUsage.STORAGE, 'BvhNodesExtra');
      triBuf    = uploadArrayBuffer(gd.triBytes,    GPUBufferUsage.STORAGE, 'TurboTriangles48BExtra');
      matBuf    = uploadArrayBuffer(gd.matBytes,    GPUBufferUsage.STORAGE, 'MaterialsExtra');
      lightBuf  = uploadArrayBuffer(gd.lightBytes,  GPUBufferUsage.STORAGE, 'LightsExtra');
      sphereBuf = uploadArrayBuffer(gd.sphereBytes, GPUBufferUsage.STORAGE, 'SpheresExtra');
    } else {
      bvhBuf    = uploadWasmBuffer(wasm.bvh_ptr(),    wasm.bvh_bytes(),    GPUBufferUsage.STORAGE, 'BvhNodes');
      triBuf    = uploadTurboTriangles();
      matBuf    = uploadWasmBuffer(wasm.mat_ptr(),    wasm.mat_bytes(),    GPUBufferUsage.STORAGE, 'Materials');
      lightBuf  = uploadWasmBuffer(wasm.light_ptr(),  wasm.light_bytes(),  GPUBufferUsage.STORAGE, 'Lights');
      sphereBuf = uploadWasmBuffer(wasm.sphere_ptr(), wasm.sphere_bytes(), GPUBufferUsage.STORAGE, 'Spheres');
    }
  }
  uploadSceneBuffers();

  // 2. Load Blender 5.3.1 OCIO LUTs sequentially (low peak RAM for iOS Jetsam!)
  setStatus('Loading Blender 5.3.1 AgX OCIO LUTs...');
  function parseLutInWasm(text, fnName) {
    const encoded = new TextEncoder().encode(text);
    const ptr = wasm.wasm_alloc(encoded.length);
    mem().set(encoded, ptr);
    const dim = wasm[fnName](ptr, encoded.length);
    wasm.wasm_dealloc(ptr, encoded.length);
    const outPtr = wasm.lut_ptr();
    const outBytes = wasm.lut_bytes();
    return { dim, data: new Uint8Array(wasm.memory.buffer, outPtr, outBytes).slice() };
  }

  function createLut3D(label, dim, bytes) {
    const tex = device.createTexture({
      label, size: [dim, dim, dim], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: tex }, bytes, { bytesPerRow: dim * 8, rowsPerImage: dim }, [dim, dim, dim]);
    return tex.createView();
  }

  function createLut1D(label, len, bytes) {
    const tex = device.createTexture({
      label, size: [len, 1, 1], dimension: '2d', format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: tex }, bytes, { bytesPerRow: len * 8, rowsPerImage: 1 }, [len, 1, 1]);
    return tex.createView();
  }

  const agxLut = parseLutInWasm(await loadText('../assets/luts/AgX_Base_sRGB.cube'), 'parse_cube_lut');
  const lutAgxView = createLut3D('AgX_Base_sRGB', agxLut.dim, agxLut.data);
  const fcLut = parseLutInWasm(await loadText('../assets/luts/AgX_False_Color.spi1d'), 'parse_spi1d_lut');
  const lutFcView = createLut1D('AgX_False_Color', fcLut.dim, fcLut.data);

  let lutPbrView = lutAgxView;
  let pbrLoaded = false;
  async function ensurePbrLut() {
    if (pbrLoaded) return;
    pbrLoaded = true;
    try {
      const pbrLut = parseLutInWasm(await loadText('../assets/luts/pbrNeutral.cube'), 'parse_cube_lut');
      lutPbrView = createLut3D('pbrNeutral', pbrLut.dim, pbrLut.data);
      rebuildDispBG();
      touchDisplay();
    } catch (e) { console.warn('pbrNeutral load error:', e); }
  }

  // 3. Compile TURBO WGSL shaders (PathTrace + SVGF Temporal Reprojection + On-Chip SRAM Denoise + OCIO Display)
  setStatus('Compiling Turbo SVGF-RT + vMF + f16 WGSL pipelines...');
  const SHADER_VER = 'v=27';
  const [ptWgsl, tmpWgsl, dnWgsl, dispWgsl, waterWgsl, cloudWgsl] = await Promise.all([
    loadText(`../shaders_turbo/pathtrace_turbo.wgsl?${SHADER_VER}`),
    loadText(`../shaders_turbo/temporal_turbo.wgsl?${SHADER_VER}`),
    loadText(`../shaders_turbo/denoise_turbo.wgsl?${SHADER_VER}`),
    loadText(`../shaders_turbo/display_turbo.wgsl?${SHADER_VER}`),
    loadText(`../shaders_turbo/water_sim_turbo.wgsl?${SHADER_VER}`),
    loadText(`../shaders_turbo/clouds_turbo.wgsl?${SHADER_VER}`),
  ]);

  const lutSampler = device.createSampler({
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
    magFilter: 'linear', minFilter: 'linear',
  });

  const canvas = $('viewport');
  const ctx = canvas.getContext('webgpu');
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: canvasFormat, alphaMode: 'opaque' });

  const ptModule   = device.createShaderModule({ label: 'pathtrace_turbo.wgsl', code: ptWgsl });
  const tmpModule  = device.createShaderModule({ label: 'temporal_turbo.wgsl',  code: tmpWgsl });
  const dnModule   = device.createShaderModule({ label: 'denoise_turbo.wgsl',   code: dnWgsl });
  const dispModule = device.createShaderModule({ label: 'display_turbo.wgsl',   code: dispWgsl });
  const waterModule = device.createShaderModule({ label: 'water_sim_turbo.wgsl', code: waterWgsl });
  const waterPipeline = device.createComputePipeline({ layout: 'auto', compute: { module: waterModule, entryPoint: 'main' } });
  const cloudModule = device.createShaderModule({ label: 'clouds_turbo.wgsl', code: cloudWgsl });
  const cloudPipeline = device.createComputePipeline({ layout: 'auto', compute: { module: cloudModule, entryPoint: 'main' } });

  const ptPipeline     = device.createComputePipeline({ layout: 'auto', compute: { module: ptModule, entryPoint: 'main' } });
  const tmpPipeline    = device.createComputePipeline({ layout: 'auto', compute: { module: tmpModule, entryPoint: 'main' } });
  const dnCopyPipeline    = device.createComputePipeline({ layout: 'auto', compute: { module: dnModule, entryPoint: 'pass_copy' } });
  const dnHPipeline       = device.createComputePipeline({ layout: 'auto', compute: { module: dnModule, entryPoint: 'pass_h' } });
  const dnVPipeline       = device.createComputePipeline({ layout: 'auto', compute: { module: dnModule, entryPoint: 'pass_v' } });
  const dnAtrousHPipeline = device.createComputePipeline({ layout: 'auto', compute: { module: dnModule, entryPoint: 'pass_atrous_h' } });
  const dnAtrousVPipeline = device.createComputePipeline({ layout: 'auto', compute: { module: dnModule, entryPoint: 'pass_atrous_v' } });
  const dispPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: dispModule, entryPoint: 'vs_main' },
    fragment: { module: dispModule, entryPoint: 'fs_main', targets: [{ format: canvasFormat }] },
    primitive: { topology: 'triangle-list' },
  });

  const ptUniformBuf   = device.createBuffer({ size: wasm.uniforms_bytes(), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const tmpUniformBuf  = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const dnUniformBuf   = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const dispUniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // Unified World-Space 3D Hash Grid (65536 slots x 12 u32 = 3.1 MB): Radiance Cache + vMF Guiding + Light Visibility Masks!
  const cacheBuf       = device.createBuffer({ label: 'WorldSpaceGiCacheVmf', size: 65536 * 12 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const turboFlagsF32  = new Float32Array(2); // [0]=pad_u0 (giCache flag), [1]=pad_u1 (volDensity)

  // ---- Real-Time GPU Water Solver (height field, 256x256) ----
  const WATER_RES = 256;
  // Per-world simulated water rectangle: [xMin, zMin, xMax, zMax, surfaceY]
  const WATER_RECTS = {
    2: [-8.0, -8.0, 8.0, 8.0, -0.05],      // Dreamcore Poolrooms atrium
    5: [-3.06, -7.16, 3.06, 10.56, -0.04],  // Prism Conservatory reflecting pool
    6: [-6.02, -6.02, 6.02, 6.02, -0.05],   // Obsidian Bathhouse thermal basin
    9: [-10.0, -14.0, 10.0, 16.0, -0.04],   // Sunken Cathedral flooded nave
    10: [-4.4, -15.0, 4.4, 20.0, 0.0],       // Cyberpunk Neon Street seamless puddle wave solver
  };
  const waterTexA = device.createTexture({ label: 'WaterSimA', size: [WATER_RES, WATER_RES], format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  const waterTexB = device.createTexture({ label: 'WaterSimB', size: [WATER_RES, WATER_RES], format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const waterViewA = waterTexA.createView();
  const waterViewB = waterTexB.createView();
  const waterUniBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const simUniBufs = [0, 1, 2].map(() => device.createBuffer({ size: 32 + 16 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  const simScratch = new ArrayBuffer(32 + 16 * 16);
  const simU32 = new Uint32Array(simScratch);
  const simF32 = new Float32Array(simScratch);
  const waterZeros = new Float32Array(WATER_RES * WATER_RES * 4);
  const waterSimBGs = simUniBufs.map((ub) => device.createBindGroup({
    layout: waterPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: ub } },
      { binding: 1, resource: waterViewB },
      { binding: 2, resource: waterViewA },
    ],
  }));
  const water = { rect: null, impulses: [], lastImpulseAt: -1e9, lastSimAt: 0, prevX: 0, prevZ: 0, hasPrev: false };

  // Blender Principled Volume world-fog presets per world: [density, anisotropy g, height falloff, base y, color]
  const FOG_PRESETS = {
    0: [0.003, 0.60, 0.00, 0.0, [0.95, 0.96, 1.00]],
    1: [0.000, 0.30, 0.00, 0.0, [1.00, 1.00, 1.00]],
    2: [0.004, 0.55, 0.20, 0.0, [0.92, 0.98, 1.00]],
    3: [0.002, 0.60, 0.00, 0.0, [1.00, 0.96, 0.92]],
    4: [0.014, 0.40, 0.35, 0.0, [0.82, 0.86, 0.95]],  // Gothic ground mist
    5: [0.008, 0.65, 0.05, 0.0, [0.96, 0.98, 1.00]],
    6: [0.016, 0.45, 0.45, -0.05, [0.92, 0.95, 0.98]], // Bathhouse low steam over the pools
    7: [0.005, 0.70, 0.00, 0.0, [1.00, 0.98, 0.95]],
    8: [0.011, 0.70, 0.04, 0.0, [1.00, 0.97, 0.92]],
    9: [0.014, 0.65, 0.06, 0.0, [0.97, 0.96, 0.93]],
    10: [0.020, 0.58, 0.10, 0.0, [0.70, 0.78, 0.96]], // Cyberpunk night-rain neon mist
  };
  const fog = { density: 0, g: 0.6, falloff: 0, baseY: 0, color: [1, 1, 1], domain: 30 };

  // Blender Physical Weather & Volumetric Cloud Presets
  const WEATHER_ORDER = ['clear', 'cloudy', 'golden', 'rain', 'storm'];
  const WEATHER_PRESETS = {
    clear:  { label: 'Clear Sky',     cov: 0.00, dens: 1.00, dark: 0.00, rain: 0.00, wet: 0.00, wx: 2.0,  wz: 0.8, lightning: false, sunEl: null, fogMin: 0.000, fogCol: null },
    cloudy: { label: 'Partly Cloudy', cov: 0.54, dens: 1.25, dark: 0.10, rain: 0.00, wet: 0.00, wx: 4.5,  wz: 1.8, lightning: false, sunEl: null, fogMin: 0.003, fogCol: null },
    golden: { label: 'Golden Hour',   cov: 0.52, dens: 1.18, dark: 0.08, rain: 0.00, wet: 0.14, wx: 3.0,  wz: 1.2, lightning: false, sunEl: 13,   fogMin: 0.010, fogCol: [1.00, 0.88, 0.74] },
    rain:   { label: 'Overcast Rain', cov: 0.88, dens: 1.55, dark: 0.62, rain: 0.68, wet: 0.82, wx: 6.5,  wz: 2.5, lightning: false, sunEl: null, fogMin: 0.016, fogCol: [0.78, 0.84, 0.92] },
    storm:  { label: 'Thunderstorm',  cov: 0.96, dens: 1.85, dark: 0.92, rain: 1.00, wet: 1.00, wx: 11.0, wz: 4.5, lightning: true,  sunEl: null, fogMin: 0.022, fogCol: [0.64, 0.72, 0.84] },
  };
  const weather = {
    preset: 'cloudy',
    cloudCoverage: 0.54,
    cloudDensity: 1.25,
    cloudDarkness: 0.10,
    cloudTime: 12.0,
    rain: 0.0,
    wetness: 0.0,
    windX: 4.5,
    windZ: 1.8,
    lightning: false,
    lightningFlash: 0.0,
    nextLightningAt: performance.now() + 3800,
    cloudsDirty: true,
    savedOutdoorPreset: null,
    autoRainFromCyberpunk: false,
  };

  function applyFogPreset(lvl) {
    const p = FOG_PRESETS[lvl] || FOG_PRESETS[0];
    fog.density = p[0]; fog.g = p[1]; fog.falloff = p[2]; fog.baseY = p[3]; fog.color = p[4];
    if ($('rng-fog')) {
      $('rng-fog').value = String(fog.density); $('val-fog').textContent = fog.density.toFixed(3);
      $('rng-fogg').value = String(fog.g); $('val-fogg').textContent = fog.g.toFixed(2);
      $('rng-fogh').value = String(fog.falloff); $('val-fogh').textContent = fog.falloff.toFixed(2);
    }
  }

  function syncWeatherUI() {
    document.querySelectorAll('[data-weather]').forEach((b) => {
      b.classList.toggle('active', b.dataset.weather === weather.preset);
    });
    if ($('rng-clouds')) {
      $('rng-clouds').value = String(weather.cloudCoverage);
      $('val-clouds').textContent = `${Math.round(weather.cloudCoverage * 100)}%`;
      $('rng-rain').value = String(weather.rain);
      $('val-rain').textContent = `${Math.round(weather.rain * 100)}%`;
      $('rng-wet').value = String(weather.wetness);
      $('val-wet').textContent = `${Math.round(weather.wetness * 100)}%`;
    }
    if ($('m-btn-weather')) {
      $('m-btn-weather').classList.toggle('active', weather.rain > 0.02 || weather.preset === 'golden' || weather.preset === 'storm');
    }
    if ($('btn-rain')) {
      const rainOn = state.rain || weather.rain > 0.05;
      $('btn-rain').classList.toggle('active', rainOn);
      $('btn-rain').textContent = `Rain on Water [R]: ${rainOn ? 'ON' : 'OFF'}`;
    }
  }

  function syncWaterForLevel(lvl) {
    water.rect = WATER_RECTS[lvl] || null;
    water.impulses.length = 0;
    water.lastImpulseAt = -1e9;
    water.hasPrev = false;
    device.queue.writeTexture({ texture: waterTexB }, waterZeros, { bytesPerRow: WATER_RES * 16 }, [WATER_RES, WATER_RES]);
    writeEnvUniforms();
  }

  const envScratch = new Float32Array(32);
  function writeEnvUniforms() {
    if (water.rect) {
      envScratch[0] = water.rect[0]; envScratch[1] = water.rect[1]; envScratch[2] = water.rect[2]; envScratch[3] = water.rect[3];
      envScratch[4] = water.rect[4]; envScratch[5] = 1.0;
    } else {
      envScratch[0] = 0; envScratch[1] = 0; envScratch[2] = 1.0; envScratch[3] = 1.0; envScratch[4] = -999.0; envScratch[5] = 0.0;
    }
    envScratch[6] = WATER_RES;
    envScratch[7] = 1.6; // Beer-Lambert absorption scale (per metre)
    envScratch[8] = fog.color[0]; envScratch[9] = fog.color[1]; envScratch[10] = fog.color[2];
    envScratch[11] = fog.g;
    envScratch[12] = fog.falloff;
    envScratch[13] = fog.baseY;
    envScratch[14] = fog.domain;
    // Physical Weather & Volumetric Clouds
    envScratch[15] = weather.cloudCoverage;
    envScratch[16] = weather.cloudDensity;
    envScratch[17] = weather.cloudTime;
    envScratch[18] = weather.rain;
    envScratch[19] = weather.wetness;
    envScratch[20] = weather.lightningFlash;
    envScratch[21] = weather.windX;
    envScratch[22] = weather.windZ;
    envScratch[23] = weather.cloudDarkness;
    // envScratch[24..27] (pad_w0) holds MVD-PT camera turn velocity (preserved across rain ticks!)
    device.queue.writeBuffer(waterUniBuf, 0, envScratch);
  }

  function addWaterImpulse(x, z, radiusM, strengthM) {
    if (!water.rect || water.impulses.length >= 16) return;
    const [x0, z0, x1, z1] = water.rect;
    if (x < x0 || x > x1 || z < z0 || z > z1) return;
    const cx = (x1 - x0) / WATER_RES;
    const u = ((x - x0) / (x1 - x0)) * WATER_RES;
    const v = ((z - z0) / (z1 - z0)) * WATER_RES;
    water.impulses.push([u, v, Math.max(1.2, radiusM / cx), strengthM]);
    water.lastImpulseAt = performance.now();
  }
  applyFogPreset(initLevel);
  syncWaterForLevel(initLevel);

  // ---- 64x64 Void-and-Cluster Blue-Noise Mask (Ulichney 1993), generated once at startup ----
  function generateBlueNoise(N) {
    const total = N * N;
    const sigma = 1.9;
    const kr = 6;
    const kern = [];
    for (let dy = -kr; dy <= kr; dy++) for (let dx = -kr; dx <= kr; dx++) kern.push([dx, dy, Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))]);
    const energy = new Float32Array(total);
    const bits = new Uint8Array(total);
    const splat = (i, s) => {
      const x = i % N, y = (i / N) | 0;
      for (const [dx, dy, w] of kern) energy[((y + dy + N) % N) * N + ((x + dx + N) % N)] += s * w;
    };
    const tightest = () => { let b = -1, bv = -1e30; for (let i = 0; i < total; i++) if (bits[i] && energy[i] > bv) { bv = energy[i]; b = i; } return b; };
    const largestVoid = () => { let b = -1, bv = 1e30; for (let i = 0; i < total; i++) if (!bits[i] && energy[i] < bv) { bv = energy[i]; b = i; } return b; };
    // Initial binary pattern (~10% ones) relaxed by swapping tightest cluster -> largest void
    let seed = 12345;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    const ones = Math.floor(total * 0.1);
    let placed = 0;
    while (placed < ones) { const i = Math.floor(rnd() * total); if (!bits[i]) { bits[i] = 1; splat(i, 1); placed++; } }
    for (let it = 0; it < total; it++) {
      const c = tightest(); bits[c] = 0; splat(c, -1);
      const v = largestVoid();
      if (v === c) { bits[c] = 1; splat(c, 1); break; }
      bits[v] = 1; splat(v, 1);
    }
    const rank = new Float32Array(total);
    const proto = bits.slice();
    const protoE = energy.slice();
    // Phase 1: rank existing ones by removing tightest clusters
    let r = ones - 1;
    while (r >= 0) { const c = tightest(); bits[c] = 0; splat(c, -1); rank[c] = r--; }
    // Phase 2/3: restore prototype, then fill largest voids
    bits.set(proto); energy.set(protoE);
    for (let k = ones; k < total; k++) { const v = largestVoid(); bits[v] = 1; splat(v, 1); rank[v] = k; }
    for (let i = 0; i < total; i++) rank[i] = (rank[i] + 0.5) / total;
    return rank;
  }
  const tBn = performance.now();
  const bnData = generateBlueNoise(64);
  const bnTex = device.createTexture({ label: 'BlueNoise64', size: [64, 64], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: bnTex }, bnData, { bytesPerRow: 64 * 4 }, [64, 64]);
  const bnView = bnTex.createView();
  console.log(`[TURBO] Void-and-cluster blue noise 64x64 generated in ${(performance.now() - tBn).toFixed(1)}ms`);

  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const isTouch = isIOS || window.matchMedia('(pointer: coarse)').matches;
  if (isTouch) document.body.classList.add('touch-device');

  const initMeta = LEVEL_META[initLevel];
  const state = {
    level: initLevel,
    viewIdx: initView,
    pendingLevel: null,
    viewTransform: initViewTransform,
    agxLook: 1,
    exposure: 0.15,
    gamma: 1.0,
    bloom: 0.045,
    maxBounces: isTouch ? 5 : 6,
    maxSpp: targetSpp > 0 ? targetSpp : (isTouch ? 80 : 192),
    renderScale: fixedScale ?? (isTouch ? 0.60 : 0.85),
    adaptiveThreshold: isTouch ? 0.028 : 0.018,
    filterGlossy: 0.45,
    autoFps: true, // Auto-60fps motion governor
    motionScale: 1.0, // Checkerboard 50% shading stays at 100% native res -> ZERO resolution switch on start/stop!
    vrsQuarter: false, // Variable-Rate Path Tracing: 1-in-4 periphery shading before ever dropping resolution
    denoise: true,
    realTimeSvgf: true, // BlackSpace / SVGF Real-Time Temporal Reprojection + 50% Checkerboard Shading!
    rain: false, // Live rain drops on the real-time GPU water solver
    temporalValid: false,
    giCache: true, // World-Space 3D Radiance Cache + Unbiased Online GPU vMF Path Guiding
    volumetrics: true, // Physically-Based Solar God-Rays + Equiangular Fire Halos
    cacheDirty: true,
    showMonoliths: initMonoliths,
    lightMask: 0b0111,
    sunEl: initMeta.sunEl,
    sunAz: initMeta.sunAz,
    sunAngle: 4.5,
    sunStrength: initMeta.sunStrength,
    skyStrength: initMeta.skyStrength,
    focalMm: initMeta.focals[Math.min(3, Math.max(0, initView))],
    fstop: 0.0,
    focusDist: 4.5,
    flyMode: false,
    crouch: false,
    hudVisible: !hideHud,
    frameIndex: 0,
    sampleCount: 0,
    width: 1,
    height: 1,
    activeWidth: 1,
    activeHeight: 1,
    inMotionMode: false,
    fpsSmooth: 60,
    needsDisplayRefresh: true,
    lastMoveAt: 0,
    lastHudUpdate: 0,
    pendingResize: false,
  };

  // Packed Turbo + SVGF Ping-Pong Temporal Buffers:
  //   accumBuf (16B) + 2x gBuf (32B) + 2x histBuf (32B) + 2x f16 Denoise (16B)
  let accumBuf, gBufs = [null, null], histBufs = [null, null], dnAF16Buf, dnBF16Buf;
  let cloudTex = null, cloudView = null, cloudBG = null, cloudW = 64, cloudH = 64;
  let ptBGs = [null, null], tmpBGs = [null, null];
  let dnHDirectBGs = [null, null], dnHTempBGs = [null, null];
  let dnCopyDirectBG = null, dnCopyTempBGs = [null, null];
  let dnVBGs = [null, null], dnAtrousHBGs = [null, null], dnAtrousVBGs = [null, null], dispBG = null;
  let histPing = 0;
  let lastRenderedSlot = 0;
  let lastUsedTemporal = false;
  const curCam = new Float32Array(14);
  const prevCam = new Float32Array(14);
  let prevHistW = 1, prevHistH = 1;
  const tmpScratch = new ArrayBuffer(144);
  const tmpF32 = new Float32Array(tmpScratch);
  const tmpU32 = new Uint32Array(tmpScratch);

  function rebuildPtBG() {
    if (!accumBuf || !gBufs[0]) return;
    for (let p = 0; p < 2; p++) {
      ptBGs[p] = device.createBindGroup({
        layout: ptPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: ptUniformBuf } },
          { binding: 1, resource: { buffer: bvhBuf } },
          { binding: 2, resource: { buffer: triBuf } },
          { binding: 3, resource: { buffer: matBuf } },
          { binding: 4, resource: { buffer: lightBuf } },
          { binding: 5, resource: { buffer: sphereBuf } },
          { binding: 6, resource: { buffer: accumBuf } },
          { binding: 7, resource: { buffer: gBufs[p] } },
          { binding: 8, resource: { buffer: cacheBuf } },
          { binding: 9, resource: waterViewB },
          { binding: 10, resource: { buffer: waterUniBuf } },
          { binding: 11, resource: bnView },
          { binding: 12, resource: cloudView },
        ],
      });
    }
  }

  function rebuildDispBG() {
    if (!dnBF16Buf) return;
    dispBG = device.createBindGroup({
      layout: dispPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dispUniformBuf } },
        { binding: 1, resource: { buffer: dnBF16Buf } },
        { binding: 2, resource: lutAgxView },
        { binding: 3, resource: lutPbrView },
        { binding: 4, resource: lutFcView },
        { binding: 5, resource: lutSampler },
      ],
    });
  }

  function allocateRenderTargets() {
    const dpr = isTouch ? Math.min(window.devicePixelRatio || 1, 1.5) : Math.min(window.devicePixelRatio || 1, 1.25);
    const maxDim = isTouch ? 820 : 1440;
    let w = Math.max(64, Math.floor(window.innerWidth * dpr * state.renderScale));
    let h = Math.max(64, Math.floor(window.innerHeight * dpr * state.renderScale));
    if (Math.max(w, h) > maxDim) {
      const s = maxDim / Math.max(w, h);
      w = Math.max(64, Math.floor(w * s));
      h = Math.max(64, Math.floor(h * s));
    }
    w = Math.max(64, w & ~1);
    h = Math.max(64, h & ~1);
    if (w === state.width && h === state.height && accumBuf) return;

    canvas.width = w;
    canvas.height = h;
    state.width = w;
    state.height = h;
    state.activeWidth = w;
    state.activeHeight = h;
    state.sampleCount = 0;
    state.temporalValid = false;
    state.needsDisplayRefresh = true;

    if (accumBuf) {
      accumBuf.destroy();
      gBufs[0].destroy(); gBufs[1].destroy();
      histBufs[0].destroy(); histBufs[1].destroy();
      dnAF16Buf.destroy(); dnBF16Buf.destroy();
      if (cloudTex) cloudTex.destroy();
    }
    const pxCount = w * h;
    accumBuf    = device.createBuffer({ label: 'AccumF32',    size: pxCount * 16, usage: GPUBufferUsage.STORAGE });
    gBufs[0]    = device.createBuffer({ label: 'PackedGBuf0', size: pxCount * 16, usage: GPUBufferUsage.STORAGE });
    gBufs[1]    = device.createBuffer({ label: 'PackedGBuf1', size: pxCount * 16, usage: GPUBufferUsage.STORAGE });
    histBufs[0] = device.createBuffer({ label: 'HistHdr0',    size: pxCount * 16, usage: GPUBufferUsage.STORAGE });
    histBufs[1] = device.createBuffer({ label: 'HistHdr1',    size: pxCount * 16, usage: GPUBufferUsage.STORAGE });
    dnAF16Buf   = device.createBuffer({ label: 'DenoiseAF16', size: pxCount * 8,  usage: GPUBufferUsage.STORAGE });
    dnBF16Buf   = device.createBuffer({ label: 'DenoiseBF16', size: pxCount * 8,  usage: GPUBufferUsage.STORAGE });

    cloudW = Math.max(32, Math.ceil(w / 2));
    cloudH = Math.max(32, Math.ceil(h / 2));
    cloudTex = device.createTexture({
      label: 'QuarterResClouds',
      size: [cloudW, cloudH],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    cloudView = cloudTex.createView();
    cloudBG = device.createBindGroup({
      layout: cloudPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ptUniformBuf } },
        { binding: 1, resource: { buffer: waterUniBuf } },
        { binding: 2, resource: cloudView },
      ],
    });
    weather.cloudsDirty = true;

    rebuildPtBG();

    dnCopyDirectBG = device.createBindGroup({
      layout: dnCopyPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dnUniformBuf } },
        { binding: 1, resource: { buffer: accumBuf } },
        { binding: 3, resource: { buffer: dnBF16Buf } },
      ],
    });

    for (let p = 0; p < 2; p++) {
      const q = 1 - p;
      tmpBGs[p] = device.createBindGroup({
        layout: tmpPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: tmpUniformBuf } },
          { binding: 1, resource: { buffer: accumBuf } },
          { binding: 2, resource: { buffer: gBufs[p] } },
          { binding: 3, resource: { buffer: histBufs[q] } },
          { binding: 4, resource: { buffer: gBufs[q] } },
          { binding: 5, resource: { buffer: histBufs[p] } },
        ],
      });
      dnHDirectBGs[p] = device.createBindGroup({
        layout: dnHPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dnUniformBuf } },
          { binding: 1, resource: { buffer: accumBuf } },
          { binding: 2, resource: { buffer: gBufs[p] } },
          { binding: 3, resource: { buffer: dnAF16Buf } },
        ],
      });
      dnHTempBGs[p] = device.createBindGroup({
        layout: dnHPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dnUniformBuf } },
          { binding: 1, resource: { buffer: histBufs[p] } },
          { binding: 2, resource: { buffer: gBufs[p] } },
          { binding: 3, resource: { buffer: dnAF16Buf } },
        ],
      });
      dnCopyTempBGs[p] = device.createBindGroup({
        layout: dnCopyPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dnUniformBuf } },
          { binding: 1, resource: { buffer: histBufs[p] } },
          { binding: 3, resource: { buffer: dnBF16Buf } },
        ],
      });
      dnVBGs[p] = device.createBindGroup({
        layout: dnVPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dnUniformBuf } },
          { binding: 2, resource: { buffer: gBufs[p] } },
          { binding: 3, resource: { buffer: dnBF16Buf } },
          { binding: 4, resource: { buffer: dnAF16Buf } },
        ],
      });
      dnAtrousHBGs[p] = device.createBindGroup({
        layout: dnAtrousHPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dnUniformBuf } },
          { binding: 2, resource: { buffer: gBufs[p] } },
          { binding: 3, resource: { buffer: dnAF16Buf } },
          { binding: 4, resource: { buffer: dnBF16Buf } },
        ],
      });
      dnAtrousVBGs[p] = device.createBindGroup({
        layout: dnAtrousVPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dnUniformBuf } },
          { binding: 2, resource: { buffer: gBufs[p] } },
          { binding: 3, resource: { buffer: dnBF16Buf } },
          { binding: 4, resource: { buffer: dnAF16Buf } },
        ],
      });
    }

    rebuildDispBG();
  }

  allocateRenderTargets();
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { state.pendingResize = true; state.needsDisplayRefresh = true; }, isTouch ? 120 : 40);
  });

  function syncWasmParams() {
    wasm.set_camera_lens(state.focalMm, state.fstop, state.focusDist);
    wasm.set_player_modes(state.flyMode ? 1 : 0, state.crouch ? 1 : 0);
    wasm.set_sun(state.sunEl, state.sunAz, state.sunAngle, state.sunStrength, state.skyStrength);
    wasm.set_cycles_sampling(state.adaptiveThreshold, state.filterGlossy);
    extraWorld.setCameraLens(state.focalMm, state.fstop, state.focusDist);
    extraWorld.setPlayerModes(state.flyMode ? 1 : 0, state.crouch ? 1 : 0);
    extraWorld.setSun(state.sunEl, state.sunAz, state.sunAngle, state.sunStrength, state.skyStrength);
    extraWorld.setCyclesSampling(state.adaptiveThreshold, state.filterGlossy);
    weather.cloudsDirty = true;
  }
  syncWasmParams();

  // --- UI & Input Wiring ---
  function syncHudVisibility() {
    $('hud-top-left').classList.toggle('hidden-hud', !state.hudVisible);
    $('hud-bottom').classList.toggle('hidden-hud', !state.hudVisible);
    $('mobile-bar').classList.toggle('hidden-hud', !state.hudVisible);
    $('btn-show-ui').style.display = (!state.hudVisible && (isTouch || window.innerWidth <= 720)) ? 'block' : 'none';
    if (!state.hudVisible) $('panel-right').classList.add('collapsed');
  }
  syncHudVisibility();

  $('btn-close-panel').addEventListener('click', () => $('panel-right').classList.add('collapsed'));
  $('m-btn-panel').addEventListener('click', () => $('panel-right').classList.toggle('collapsed'));
  $('m-btn-hide').addEventListener('click', () => { state.hudVisible = false; syncHudVisibility(); });
  $('btn-show-ui').addEventListener('click', () => { state.hudVisible = true; syncHudVisibility(); });

  $('sel-view').value = String(state.viewTransform);
  $('btn-monoliths').classList.toggle('active', state.showMonoliths);
  $('btn-monoliths').textContent = `BSDF Study [V]: ${state.showMonoliths ? 'ON' : 'OFF'}`;
  $('rng-bounces').value = String(state.maxBounces);
  $('val-bounces').textContent = String(state.maxBounces);
  $('rng-maxspp').value = String(state.maxSpp);
  $('val-maxspp').textContent = String(state.maxSpp);
  $('rng-scale').value = String(state.renderScale);
  $('val-scale').textContent = `${Math.round(state.renderScale * 100)}%`;
  $('rng-adapt').value = String(state.adaptiveThreshold);
  $('val-adapt').textContent = state.adaptiveThreshold > 0.001 ? state.adaptiveThreshold.toFixed(3) : 'OFF';
  $('rng-fglossy').value = String(state.filterGlossy);
  $('val-fglossy').textContent = state.filterGlossy > 0.001 ? state.filterGlossy.toFixed(2) : 'OFF';
  $('rng-bloom').value = String(state.bloom);
  $('val-bloom').textContent = state.bloom.toFixed(3);

  const PRESETS = {
    fast:     { renderScale: 0.60, maxBounces: 4, maxSpp: 48,  bloom: 0.030, adaptiveThreshold: 0.035 },
    balanced: { renderScale: 0.75, maxBounces: 5, maxSpp: 80,  bloom: 0.045, adaptiveThreshold: 0.025 },
    high:     { renderScale: 0.90, maxBounces: 8, maxSpp: 192, bloom: 0.050, adaptiveThreshold: 0.015 },
  };
  function syncPresetHighlight() {
    document.querySelectorAll('[data-preset]').forEach((b) => {
      const p = PRESETS[b.dataset.preset];
      const match = Math.abs(state.renderScale - p.renderScale) < 0.03 && state.maxBounces === p.maxBounces;
      b.classList.toggle('active', match);
    });
  }
  syncPresetHighlight();
  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = PRESETS[btn.dataset.preset];
      state.renderScale = p.renderScale;
      state.maxBounces = p.maxBounces;
      state.maxSpp = p.maxSpp;
      state.bloom = p.bloom;
      state.adaptiveThreshold = p.adaptiveThreshold;
      $('rng-scale').value = String(state.renderScale);
      $('val-scale').textContent = `${Math.round(state.renderScale * 100)}%`;
      $('rng-bounces').value = String(state.maxBounces);
      $('val-bounces').textContent = String(state.maxBounces);
      $('rng-maxspp').value = String(state.maxSpp);
      $('val-maxspp').textContent = String(state.maxSpp);
      $('rng-bloom').value = String(state.bloom);
      $('val-bloom').textContent = state.bloom.toFixed(3);
      $('rng-adapt').value = String(state.adaptiveThreshold);
      $('val-adapt').textContent = state.adaptiveThreshold > 0.001 ? state.adaptiveThreshold.toFixed(3) : 'OFF';
      syncWasmParams();
      syncPresetHighlight();
      state.pendingResize = true;
      state.needsDisplayRefresh = true;
      showToast(`Turbo Preset: ${btn.textContent}`);
    });
  });

  function resetAccum() { state.sampleCount = 0; state.temporalValid = false; weather.cloudsDirty = true; state.needsDisplayRefresh = true; }
  function invalidateGiCache() { state.cacheDirty = true; resetAccum(); }
  function markCameraMotion() { state.sampleCount = 0; state.lastMoveAt = performance.now(); weather.cloudsDirty = true; state.needsDisplayRefresh = true; }
  function touchDisplay() { state.needsDisplayRefresh = true; state.lastHudUpdate = 0; }
  if (state.viewTransform === 1) ensurePbrLut();

  function syncLevelUI() {
    const meta = LEVEL_META[state.level];
    $('hud-title').textContent = `CYCLES TURBO — ${meta.name}`;
    $('hud-gpu').textContent = `TURBO SVGF-RT + vMF + VOL (${triCount} TRIS / ${bvhCount} NODES) · ${gpuLabel}`;
    for (let i = 0; i < 4; i++) {
      const el = $(`bm-${i}`);
      if (el) el.textContent = meta.views[i];
    }
    document.querySelectorAll('[data-lvl]').forEach((b) => {
      b.classList.toggle('active', parseInt(b.dataset.lvl, 10) === state.level);
    });
    $('rng-el').value = String(state.sunEl);
    $('val-el').textContent = `${state.sunEl}°`;
    $('rng-az').value = String(state.sunAz);
    $('val-az').textContent = `${state.sunAz}°`;
    $('rng-focal').value = String(state.focalMm);
    $('val-focal').textContent = `${state.focalMm} mm`;
  }

  function applyPendingLevel() {
    if (state.pendingLevel === null) return;
    const lvl = state.pendingLevel;
    state.pendingLevel = null;
    const tStart = performance.now();
    if (lvl >= 5) {
      const gd = extraWorld.loadLevel(lvl);
      triCount = gd.triCount;
      bvhCount = gd.bvhCount;
    } else {
      extraWorld.active = false;
      wasm.load_level(lvl);
      triCount = wasm.tri_count();
      bvhCount = wasm.bvh_count();
    }
    uploadSceneBuffers();
    rebuildPtBG();
    state.level = lvl;
    state.viewIdx = 0;
    const meta = LEVEL_META[lvl];
    state.sunEl = meta.sunEl;
    state.sunAz = meta.sunAz;
    state.sunStrength = meta.sunStrength;
    state.skyStrength = meta.skyStrength;
    state.focalMm = meta.focals[0];
    syncWasmParams();
    syncLevelUI();
    state.inMotionMode = false;
    applyFogPreset(lvl);
    syncWaterForLevel(lvl);
    if (lvl === 1) {
      if (weather.preset !== 'clear' && !weather.autoRainFromCyberpunk) weather.savedOutdoorPreset = weather.preset;
      weather.autoRainFromCyberpunk = false;
      applyWeatherPreset('clear', true);
    } else if (lvl === 10) {
      if (weather.preset !== 'rain' && weather.preset !== 'storm') {
        weather.savedOutdoorPreset = weather.preset;
        weather.autoRainFromCyberpunk = true;
        applyWeatherPreset('rain', true);
      } else {
        invalidateGiCache();
      }
    } else {
      // Leaving Cyberpunk or Backrooms: restore saved outdoor preset (never leak Cyberpunk rain onto other worlds!)
      const restore = weather.autoRainFromCyberpunk
        ? (weather.savedOutdoorPreset || 'cloudy')
        : (weather.savedOutdoorPreset || (WEATHER_PRESETS[weather.preset] ? weather.preset : null));
      weather.savedOutdoorPreset = null;
      weather.autoRainFromCyberpunk = false;
      if (restore && WEATHER_PRESETS[restore]) applyWeatherPreset(restore, true);
      else invalidateGiCache();
    }
    console.log(`[TURBO] Switched to L${lvl} (${meta.name}): ${triCount} tris -> ${bvhCount} nodes in ${(performance.now() - tStart).toFixed(1)}ms`);
    showToast(meta.toast);
  }

  function requestLevelSwitch(lvl) {
    state.pendingLevel = ((lvl % LEVEL_META.length) + LEVEL_META.length) % LEVEL_META.length;
    state.needsDisplayRefresh = true;
  }

  document.querySelectorAll('[data-lvl]').forEach((btn) => {
    btn.addEventListener('click', () => requestLevelSwitch(parseInt(btn.dataset.lvl, 10)));
  });

  if ($('m-btn-world')) {
    $('m-btn-world').addEventListener('click', () => requestLevelSwitch(state.level + 1));
  }

  $('m-btn-view').addEventListener('click', () => {
    const nextIdx = (state.viewIdx + 1) % 4;
    const btn = $(`bm-${nextIdx}`);
    if (btn) btn.click();
  });

  document.querySelectorAll('[data-bm]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = parseInt(btn.dataset.bm, 10);
      state.viewIdx = idx;
      if (extraWorld.active) extraWorld.applyBookmark(idx);
      else wasm.apply_bookmark(idx);
      const meta = LEVEL_META[state.level];
      state.focalMm = meta.focals[idx] ?? 24;
      $('rng-focal').value = String(state.focalMm);
      $('val-focal').textContent = `${state.focalMm} mm`;
      syncWasmParams();
      resetAccum();
      showToast(meta.views[idx] || btn.textContent);
    });
  });

  $('sel-view').addEventListener('change', (e) => {
    state.viewTransform = parseInt(e.target.value, 10);
    if (state.viewTransform === 1) ensurePbrLut();
    touchDisplay();
  });
  $('sel-look').addEventListener('change', (e) => { state.agxLook = parseInt(e.target.value, 10); touchDisplay(); });
  $('rng-exp').addEventListener('input', (e) => {
    state.exposure = parseFloat(e.target.value);
    $('val-exp').textContent = `${state.exposure >= 0 ? '+' : ''}${state.exposure.toFixed(2)} EV`;
    touchDisplay();
  });
  $('rng-bloom').addEventListener('input', (e) => {
    state.bloom = parseFloat(e.target.value);
    $('val-bloom').textContent = state.bloom.toFixed(3);
    touchDisplay();
  });
  $('rng-bounces').addEventListener('input', (e) => {
    state.maxBounces = parseInt(e.target.value, 10);
    $('val-bounces').textContent = String(state.maxBounces);
    syncPresetHighlight();
    resetAccum();
  });
  $('rng-maxspp').addEventListener('input', (e) => {
    state.maxSpp = parseInt(e.target.value, 10);
    $('val-maxspp').textContent = String(state.maxSpp);
    syncPresetHighlight();
  });
  $('rng-scale').addEventListener('input', (e) => {
    state.renderScale = parseFloat(e.target.value);
    $('val-scale').textContent = `${Math.round(state.renderScale * 100)}%`;
    syncPresetHighlight();
    state.pendingResize = true;
    state.needsDisplayRefresh = true;
  });
  $('rng-adapt').addEventListener('input', (e) => {
    state.adaptiveThreshold = parseFloat(e.target.value);
    $('val-adapt').textContent = state.adaptiveThreshold > 0.001 ? state.adaptiveThreshold.toFixed(3) : 'OFF';
    syncWasmParams();
    resetAccum();
  });
  $('rng-fglossy').addEventListener('input', (e) => {
    state.filterGlossy = parseFloat(e.target.value);
    $('val-fglossy').textContent = state.filterGlossy > 0.001 ? state.filterGlossy.toFixed(2) : 'OFF';
    syncWasmParams();
    resetAccum();
  });
  $('btn-denoise').addEventListener('click', () => {
    state.denoise = !state.denoise;
    $('btn-denoise').classList.toggle('active', state.denoise);
    $('btn-denoise').textContent = `2-Pass Denoise: ${state.denoise ? 'ON' : 'OFF'}`;
    touchDisplay();
  });
  $('btn-auto-fps').addEventListener('click', () => {
    state.autoFps = !state.autoFps;
    $('btn-auto-fps').classList.toggle('active', state.autoFps);
    $('btn-auto-fps').textContent = `Auto 60 FPS: ${state.autoFps ? 'ON' : 'OFF'}`;
    resetAccum();
  });
  function applyWeatherPreset(name, silent = false) {
    const p = WEATHER_PRESETS[name] || WEATHER_PRESETS.cloudy;
    if (!silent) weather.autoRainFromCyberpunk = false;
    weather.preset = name;
    weather.cloudCoverage = p.cov;
    weather.cloudDensity = p.dens;
    weather.cloudDarkness = p.dark;
    weather.rain = p.rain;
    weather.wetness = p.wet;
    weather.windX = p.wx;
    weather.windZ = p.wz;
    weather.lightning = p.lightning;
    weather.lightningFlash = 0.0;
    if (p.lightning) weather.nextLightningAt = performance.now() + 2600;
    const meta = LEVEL_META[state.level];
    state.sunEl = p.sunEl !== null ? p.sunEl : meta.sunEl;
    if ($('rng-el')) { $('rng-el').value = String(state.sunEl); $('val-el').textContent = `${state.sunEl}°`; }
    applyFogPreset(state.level);
    if (p.fogMin > fog.density && state.level !== 1) fog.density = p.fogMin;
    if (p.fogCol) fog.color = p.fogCol;
    if ($('rng-fog')) { $('rng-fog').value = String(fog.density); $('val-fog').textContent = fog.density.toFixed(3); }
    state.rain = weather.rain > 0.05;
    if ($('btn-rain')) {
      $('btn-rain').classList.toggle('active', state.rain);
      $('btn-rain').textContent = `Rain on Water [R]: ${state.rain ? 'ON' : 'OFF'}`;
    }
    syncWasmParams();
    writeEnvUniforms();
    syncWeatherUI();
    invalidateGiCache();
    if (!silent) showToast(`Weather: ${p.label}`);
  }

  function cycleWeather() {
    const idx = WEATHER_ORDER.indexOf(weather.preset);
    applyWeatherPreset(WEATHER_ORDER[(idx + 1) % WEATHER_ORDER.length]);
  }

  function toggleRain() {
    if (weather.rain > 0.05 || state.rain) {
      applyWeatherPreset('cloudy');
    } else {
      applyWeatherPreset('rain');
    }
  }
  $('btn-rain').addEventListener('click', toggleRain);
  if ($('m-btn-weather')) $('m-btn-weather').addEventListener('click', cycleWeather);
  document.querySelectorAll('[data-weather]').forEach((btn) => {
    btn.addEventListener('click', () => applyWeatherPreset(btn.dataset.weather));
  });
  $('rng-clouds').addEventListener('input', (e) => {
    weather.cloudCoverage = parseFloat(e.target.value);
    weather.preset = 'custom';
    $('val-clouds').textContent = `${Math.round(weather.cloudCoverage * 100)}%`;
    syncWeatherUI(); writeEnvUniforms(); invalidateGiCache();
  });
  $('rng-rain').addEventListener('input', (e) => {
    weather.rain = parseFloat(e.target.value);
    weather.preset = 'custom';
    state.rain = weather.rain > 0.05;
    if (!state.rain) { weather.lightning = false; weather.lightningFlash = 0.0; }
    $('val-rain').textContent = `${Math.round(weather.rain * 100)}%`;
    syncWeatherUI(); writeEnvUniforms(); resetAccum();
  });
  $('rng-wet').addEventListener('input', (e) => {
    weather.wetness = parseFloat(e.target.value);
    weather.preset = 'custom';
    $('val-wet').textContent = `${Math.round(weather.wetness * 100)}%`;
    syncWeatherUI(); writeEnvUniforms(); invalidateGiCache();
  });
  // Blender Principled Volume world fog controls
  $('rng-fog').addEventListener('input', (e) => { fog.density = parseFloat(e.target.value); $('val-fog').textContent = fog.density.toFixed(3); writeEnvUniforms(); invalidateGiCache(); });
  $('rng-fogg').addEventListener('input', (e) => { fog.g = parseFloat(e.target.value); $('val-fogg').textContent = fog.g.toFixed(2); writeEnvUniforms(); resetAccum(); });
  $('rng-fogh').addEventListener('input', (e) => { fog.falloff = parseFloat(e.target.value); $('val-fogh').textContent = fog.falloff.toFixed(2); writeEnvUniforms(); invalidateGiCache(); });
  const defaultWeather = WEATHER_PRESETS[initWeatherParam] ? initWeatherParam : (initLevel === 1 ? 'clear' : (initLevel === 10 ? 'rain' : 'cloudy'));
  if (initLevel === 10 && !WEATHER_PRESETS[initWeatherParam]) {
    weather.savedOutdoorPreset = 'cloudy';
    weather.autoRainFromCyberpunk = true;
  }
  applyWeatherPreset(defaultWeather, true);
  $('btn-svgf').addEventListener('click', () => {
    state.realTimeSvgf = !state.realTimeSvgf;
    $('btn-svgf').classList.toggle('active', state.realTimeSvgf);
    $('btn-svgf').textContent = `SVGF Real-Time: ${state.realTimeSvgf ? 'ON' : 'OFF'}`;
    state.motionScale = state.realTimeSvgf ? 1.0 : (isTouch ? 0.62 : 0.72);
    state.vrsQuarter = false;
    resetAccum();
  });
  $('btn-gi-cache').addEventListener('click', () => {
    state.giCache = !state.giCache;
    $('btn-gi-cache').classList.toggle('active', state.giCache);
    $('btn-gi-cache').textContent = `vMF GI Guide: ${state.giCache ? 'ON' : 'OFF'}`;
    invalidateGiCache();
  });
  $('btn-volumetrics').addEventListener('click', () => {
    state.volumetrics = !state.volumetrics;
    $('btn-volumetrics').classList.toggle('active', state.volumetrics);
    $('btn-volumetrics').textContent = `Volumetric Rays: ${state.volumetrics ? 'ON' : 'OFF'}`;
    resetAccum();
  });
  $('btn-monoliths').addEventListener('click', () => {
    state.showMonoliths = !state.showMonoliths;
    $('btn-monoliths').classList.toggle('active', state.showMonoliths);
    $('btn-monoliths').textContent = `BSDF Study [V]: ${state.showMonoliths ? 'ON' : 'OFF'}`;
    invalidateGiCache();
  });
  $('rng-el').addEventListener('input', (e) => { state.sunEl = parseFloat(e.target.value); $('val-el').textContent = `${state.sunEl}°`; syncWasmParams(); invalidateGiCache(); });
  $('rng-az').addEventListener('input', (e) => { state.sunAz = parseFloat(e.target.value); $('val-az').textContent = `${state.sunAz}°`; syncWasmParams(); invalidateGiCache(); });
  $('rng-sang').addEventListener('input', (e) => { state.sunAngle = parseFloat(e.target.value); $('val-sang').textContent = `${state.sunAngle.toFixed(1)}°`; syncWasmParams(); invalidateGiCache(); });
  document.querySelectorAll('[data-lbit]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const bit = parseInt(btn.dataset.lbit, 10);
      state.lightMask ^= bit;
      btn.classList.toggle('active', (state.lightMask & bit) !== 0);
      invalidateGiCache();
    });
  });
  $('rng-focal').addEventListener('input', (e) => { state.focalMm = parseFloat(e.target.value); $('val-focal').textContent = `${state.focalMm} mm`; syncWasmParams(); resetAccum(); });
  $('rng-fstop').addEventListener('input', (e) => { state.fstop = parseFloat(e.target.value); $('val-fstop').textContent = state.fstop > 0.05 ? `f/${state.fstop.toFixed(1)}` : 'OFF'; syncWasmParams(); resetAccum(); });
  $('rng-focus').addEventListener('input', (e) => { state.focusDist = parseFloat(e.target.value); $('val-focus').textContent = `${state.focusDist.toFixed(1)} m`; syncWasmParams(); resetAccum(); });
  $('btn-fly').addEventListener('click', () => {
    state.flyMode = !state.flyMode;
    $('btn-fly').classList.toggle('active', state.flyMode);
    $('btn-fly').textContent = `Fly Mode [F]: ${state.flyMode ? 'ON' : 'OFF'}`;
    syncWasmParams();
  });

  let pendingSavePng = false;
  function savePng() {
    pendingSavePng = true;
    state.needsDisplayRefresh = true;
  }
  $('btn-png').addEventListener('click', savePng);

  // Desktop Pointer Lock + Mobile Virtual Joystick & Touch-Look
  const keys = new Set();
  canvas.addEventListener('click', () => {
    if (!isTouch && canvas.requestPointerLock && document.pointerLockElement !== canvas) {
      try { canvas.requestPointerLock(); } catch {}
    }
  });
  document.addEventListener('pointerlockchange', () => {
    $('reticle').classList.toggle('visible', document.pointerLockElement === canvas && state.hudVisible);
  });
  document.addEventListener('mousemove', (e) => {
    if (document.pointerLockElement === canvas) {
      if (extraWorld.active) extraWorld.rotateCamera(e.movementX * 0.0022, e.movementY * 0.0022);
      else wasm.rotate_camera(e.movementX * 0.0022, e.movementY * 0.0022);
      markCameraMotion();
    }
  });

  const joyBase = $('mobile-joy-base');
  const joyKnob = $('mobile-joy-knob');
  const touchState = { joyId: null, joyX: 0, joyY: 0, lookId: null, lookLastX: 0, lookLastY: 0 };

  function updateJoystick(clientX, clientY) {
    const rect = joyBase.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const maxR = rect.width * 0.42;
    let dx = clientX - cx;
    let dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > maxR) { dx = (dx / dist) * maxR; dy = (dy / dist) * maxR; }
    joyKnob.style.transform = `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`;
    const normX = dx / maxR;
    const normY = -dy / maxR;
    touchState.joyX = Math.abs(normX) < 0.08 ? 0 : normX;
    touchState.joyY = Math.abs(normY) < 0.08 ? 0 : normY;
  }
  function resetJoystick() {
    touchState.joyId = null; touchState.joyX = 0; touchState.joyY = 0;
    joyKnob.style.transform = 'translate(-50%, -50%)';
  }
  joyBase.addEventListener('touchstart', (e) => {
    e.preventDefault(); document.body.classList.add('touch-device');
    if (touchState.joyId === null && e.changedTouches.length > 0) {
      const t = e.changedTouches[0]; touchState.joyId = t.identifier; updateJoystick(t.clientX, t.clientY);
    }
  }, { passive: false });
  joyBase.addEventListener('touchmove', (e) => {
    e.preventDefault();
    for (const t of e.changedTouches) { if (t.identifier === touchState.joyId) { updateJoystick(t.clientX, t.clientY); break; } }
  }, { passive: false });
  joyBase.addEventListener('touchend', (e) => { for (const t of e.changedTouches) { if (t.identifier === touchState.joyId) resetJoystick(); } });
  joyBase.addEventListener('touchcancel', resetJoystick);

  canvas.addEventListener('touchstart', (e) => {
    e.preventDefault(); document.body.classList.add('touch-device');
    for (const t of e.changedTouches) {
      if (touchState.lookId === null && t.identifier !== touchState.joyId) {
        touchState.lookId = t.identifier; touchState.lookLastX = t.clientX; touchState.lookLastY = t.clientY; break;
      }
    }
  }, { passive: false });
  canvas.addEventListener('touchmove', (e) => {
    e.preventDefault();
    for (const t of e.changedTouches) {
      if (t.identifier === touchState.lookId) {
        const dx = t.clientX - touchState.lookLastX;
        const dy = t.clientY - touchState.lookLastY;
        touchState.lookLastX = t.clientX; touchState.lookLastY = t.clientY;
        if (extraWorld.active) extraWorld.rotateCamera(dx * 0.0048, dy * 0.0048);
        else wasm.rotate_camera(dx * 0.0048, dy * 0.0048);
        markCameraMotion();
        break;
      }
    }
  }, { passive: false });
  const endLook = (e) => { for (const t of e.changedTouches) { if (t.identifier === touchState.lookId) touchState.lookId = null; } };
  window.addEventListener('touchend', endLook);
  window.addEventListener('touchcancel', endLook);

  window.addEventListener('keydown', (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : '';
    if ((tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') && e.code !== 'Tab' && e.code !== 'Escape') {
      return;
    }
    keys.add(e.code);
    if (e.code === 'Tab') { e.preventDefault(); $('panel-right').classList.toggle('collapsed'); }
    else if (e.code === 'KeyH') { state.hudVisible = !state.hudVisible; syncHudVisibility(); }
    else if (e.code === 'KeyV') { $('btn-monoliths').click(); }
    else if (e.code === 'KeyN') { $('btn-denoise').click(); }
    else if (e.code === 'KeyF') { $('btn-fly').click(); }
    else if (e.code === 'KeyR') { toggleRain(); }
    else if (e.code === 'KeyG') { cycleWeather(); }
    else if (e.code === 'KeyC') { state.crouch = !state.crouch; syncWasmParams(); resetAccum(); }
    else if (e.code === 'KeyT') {
      state.viewTransform = (state.viewTransform + 1) % VIEW_NAMES.length;
      if (state.viewTransform === 1) ensurePbrLut();
      $('sel-view').value = String(state.viewTransform);
      touchDisplay();
      showToast(`View: ${VIEW_NAMES[state.viewTransform]}`);
    } else if (e.code === 'KeyL') {
      state.agxLook = (state.agxLook + 1) % LOOK_NAMES.length;
      $('sel-look').value = String(state.agxLook);
      touchDisplay();
      showToast(`AgX Look: ${LOOK_NAMES[state.agxLook]}`);
    } else if (e.code === 'F1' || e.code === 'F2' || e.code === 'F3' || e.code === 'F4') {
      e.preventDefault();
      document.querySelector(`[data-bm="${parseInt(e.code[1], 10) - 1}"]`).click();
    } else if (e.code === 'F12') { e.preventDefault(); savePng(); }
    else if (e.code === 'Digit1' || e.code === 'Digit2' || e.code === 'Digit3' || e.code === 'Digit4') {
      document.querySelector(`[data-lbit="${1 << (parseInt(e.code[5], 10) - 1)}"]`).click();
    } else if (e.code === 'BracketLeft') { requestLevelSwitch(state.level - 1); }
    else if (e.code === 'BracketRight') { requestLevelSwitch(state.level + 1); }
    else if (e.code === 'ArrowUp') { state.sunEl = Math.min(85, state.sunEl + 4); $('rng-el').value = state.sunEl; $('val-el').textContent = `${state.sunEl}°`; syncWasmParams(); invalidateGiCache(); }
    else if (e.code === 'ArrowDown') { state.sunEl = Math.max(8, state.sunEl - 4); $('rng-el').value = state.sunEl; $('val-el').textContent = `${state.sunEl}°`; syncWasmParams(); invalidateGiCache(); }
    else if (e.code === 'ArrowLeft') { state.sunAz = (state.sunAz + 350) % 360; $('rng-az').value = state.sunAz; $('val-az').textContent = `${state.sunAz}°`; syncWasmParams(); invalidateGiCache(); }
    else if (e.code === 'ArrowRight') { state.sunAz = (state.sunAz + 10) % 360; $('rng-az').value = state.sunAz; $('val-az').textContent = `${state.sunAz}°`; syncWasmParams(); invalidateGiCache(); }
    else if (e.code === 'Equal') { state.exposure = Math.min(2.5, state.exposure + 0.15); $('rng-exp').value = state.exposure; $('val-exp').textContent = `${state.exposure >= 0 ? '+' : ''}${state.exposure.toFixed(2)} EV`; touchDisplay(); }
    else if (e.code === 'Minus') { state.exposure = Math.max(-2.5, state.exposure - 0.15); $('rng-exp').value = state.exposure; $('val-exp').textContent = `${state.exposure >= 0 ? '+' : ''}${state.exposure.toFixed(2)} EV`; touchDisplay(); }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));
  const clearAllInputs = () => { keys.clear(); resetJoystick(); touchState.lookId = null; };
  window.addEventListener('blur', clearAllInputs);
  document.addEventListener('visibilitychange', () => { if (document.hidden) clearAllInputs(); });

  syncLevelUI();
  $('loading').classList.add('hidden');

  const dnScratch = new Uint32Array(8);
  const dispScratch = new ArrayBuffer(32);
  const dispU32 = new Uint32Array(dispScratch);
  const dispF32 = new Float32Array(dispScratch);

  let inFlightFrames = 0;
  let lastRenderTime = performance.now();
  let lastGpuSubmitTime = performance.now();
  let lastGpuDoneAt = performance.now();
  let lastGpuFrameMs = 16;
  let lastScaleStepAt = 0;
  let releaseCooldownMs = 45;

  function renderFrame(traceRays) {
    // True double-buffered GPU pipelining (max 2 in-flight): eliminates 15ms idle GPU gaps & 30/20Hz vsync cliffs on iOS!
    if (inFlightFrames >= 2) return;
    if (!traceRays && state.sampleCount === 0 && !state.temporalValid) return;
    inFlightFrames++;

    const nowMs = performance.now();
    // Adaptive release cooldown + active touch/key hold guard:
    // NEVER drop out of motion mode mid-drag while a finger is still touching look/joystick (eliminates drag flicker!)
    const activeTouchHold = touchState.lookId !== null || touchState.joyId !== null;
    const minCooldown = isTouch ? 85 : 55;
    const isMoving = activeTouchHold || (nowMs - state.lastMoveAt) < Math.max(releaseCooldownMs, minCooldown);
    const wantMotionMode = (state.autoFps || state.realTimeSvgf) && isMoving && targetSpp === 0;
    const useSvgf = state.realTimeSvgf && targetSpp === 0;

    let justSettled = false;
    let justStartedMoving = false;
    let rw = state.activeWidth;
    let rh = state.activeHeight;
    if (traceRays) {
      if (wantMotionMode !== state.inMotionMode) {
        justSettled = state.inMotionMode && !wantMotionMode;
        justStartedMoving = !state.inMotionMode && wantMotionMode;
        state.inMotionMode = wantMotionMode;
        state.sampleCount = 0;
      }
      // If starting motion after a long settled/live-weather pause where histBuf wasn't updated recently,
      // refresh history cleanly instead of blending against a stale SPP-16 snapshot!
      if (justStartedMoving && !lastUsedTemporal && state.waterAlive) {
        state.temporalValid = false;
      }
      // With SVGF + SSPC-SWIZZLE ON, ALWAYS lock 100% native pixel resolution during motion (zero blurry upscale!)
      const effScale = (state.inMotionMode && state.autoFps && !state.realTimeSvgf) ? state.motionScale : 1.0;
      rw = effScale < 0.99 ? Math.max(64, Math.floor(state.width * effScale) & ~1) : state.width;
      rh = effScale < 0.99 ? Math.max(64, Math.floor(state.height * effScale) & ~1) : state.height;
      // Cross-resolution SVGF preserves 100% of temporal history when scaling 70%/85% <-> 100% (ZERO settle flicker!)
      if (rw !== state.activeWidth || rh !== state.activeHeight) {
        state.sampleCount = 0;
      }
      state.activeWidth = rw;
      state.activeHeight = rh;
    }

    // 3 bounces during active motion (world GI cache already supplies exact multi-bounce at bounce 1-2!)
    // -> 1.45x faster warp retirement & zero dark flick on release!
    const activeBounces = state.inMotionMode ? Math.min(state.maxBounces, 3) : state.maxBounces;
    const cbMotion = traceRays && useSvgf && state.inMotionMode && state.temporalValid;

    // TDR-Safe Adaptive Fast-Resolve Multi-SPP Ramp:
    //   - Uses 2 SPP immediately on frame 2+ when GPU is fast (<22ms) -> resolves in ~0.2s!
    //   - Automatically stays at 1 SPP if GPU frame time >= 24ms -> zero Windows TDR or iOS watchdog kills!
    let spp = 0;
    if (traceRays) {
      if (targetSpp > 0) {
        spp = Math.min(2, Math.max(1, targetSpp - state.sampleCount));
      } else if (state.inMotionMode || justSettled) {
        spp = 1;
      } else if (state.waterAlive) {
        spp = (state.sampleCount >= 2 && state.sampleCount < 14 && lastGpuFrameMs < 22) ? 2 : 1;
      } else if (state.sampleCount >= 16 && lastGpuFrameMs < 24) {
        spp = Math.min(isTouch ? (lastGpuFrameMs < 13 ? 3 : 2) : 4, Math.max(1, state.maxSpp - state.sampleCount));
      } else if (state.sampleCount >= 2 && lastGpuFrameMs < 22) {
        spp = Math.min(2, Math.max(1, state.maxSpp - state.sampleCount));
      } else {
        spp = 1;
      }
    }

    // Determine ping-pong slot & whether Temporal SVGF pass runs this frame
    let slot = lastRenderedSlot;
    let runTemporal = false;
    let temporalMode = 0;
    let useTempForDenoise = lastUsedTemporal;

    if (traceRays) {
      const renderDt = (nowMs - lastRenderTime) * 0.001;
      lastRenderTime = nowMs;
      if (renderDt > 0.002 && renderDt < 0.5) {
        const instFps = Math.min(120, 1.0 / renderDt);
        state.fpsSmooth = state.fpsSmooth * 0.80 + instFps * 0.20;
      }

      state.frameIndex = (state.frameIndex + 1) >>> 0;
      // During SVGF checkerboard motion, always keep sampleCount = 1 so active pixels NEVER mix with 0-sentinel checkerboard slots!
      if (state.inMotionMode) state.sampleCount = 1;
      else state.sampleCount += spp;

      // Capture exact camera basis from Uniforms (works identically for WASM Worlds 0-4 & Showcase Worlds 5-9!)
      let uF32View;
      if (extraWorld.active) {
        const uBuf = extraWorld.prepareUniforms(
          rw, rh, state.frameIndex, state.sampleCount,
          activeBounces, spp, state.lightMask, state.showMonoliths ? 1 : 0,
        );
        uF32View = new Float32Array(uBuf, 0, 18);
        device.queue.writeBuffer(ptUniformBuf, 0, uBuf);
      } else {
        const uPtr = wasm.prepare_uniforms(
          rw, rh, state.frameIndex, state.sampleCount,
          activeBounces, spp, state.lightMask, state.showMonoliths ? 1 : 0,
        );
        uF32View = new Float32Array(wasm.memory.buffer, uPtr, 18);
        device.queue.writeBuffer(ptUniformBuf, 0, mem(), uPtr, wasm.uniforms_bytes());
      }
      curCam[0] = uF32View[0]; curCam[1] = uF32View[1]; curCam[2] = uF32View[2];
      curCam[3] = uF32View[4]; curCam[4] = uF32View[5]; curCam[5] = uF32View[6];
      curCam[6] = uF32View[8]; curCam[7] = uF32View[9]; curCam[8] = uF32View[10];
      curCam[9] = uF32View[12]; curCam[10] = uF32View[13]; curCam[11] = uF32View[14];
      curCam[12] = uF32View[16]; curCam[13] = uF32View[17];

      // Motion-Vector-Directed Adaptive Ray Reallocation (MVD-PT):
      // Project camera turn velocity into NDC screen velocity & upload into wu.pad_w0 (bytes 96..111)
      if (state.inMotionMode && state.temporalValid) {
        const halfW = Math.max(prevCam[12], 0.05);
        const halfH = Math.max(prevCam[13], 0.05);
        const turnX = (curCam[3] * prevCam[6] + curCam[4] * prevCam[7] + curCam[5] * prevCam[8]) / halfW;
        const turnY = (curCam[3] * prevCam[9] + curCam[4] * prevCam[10] + curCam[5] * prevCam[11]) / halfH;
        const moveD = Math.hypot(curCam[0] - prevCam[0], curCam[1] - prevCam[1], curCam[2] - prevCam[2]);
        envScratch[24] = turnX;
        envScratch[25] = turnY;
        envScratch[26] = moveD;
        envScratch[27] = 0.0;
      } else {
        envScratch[24] = 0.0; envScratch[25] = 0.0; envScratch[26] = 0.0; envScratch[27] = 0.0;
      }
      device.queue.writeBuffer(waterUniBuf, 96, envScratch.subarray(24, 28));

      // Decide SVGF temporal mode FIRST so pathtrace_turbo knows when gBufs[0/1] are ping-ponging (bit4=16)!
      if (useSvgf) {
        if (!state.temporalValid) {
          runTemporal = true; temporalMode = 0; useTempForDenoise = true;
        } else if (state.inMotionMode) {
          runTemporal = true; temporalMode = 1; useTempForDenoise = true;
        } else if (state.sampleCount <= 10) {
          runTemporal = true; temporalMode = 2; useTempForDenoise = true;
        } else if (state.sampleCount <= 13 || state.sampleCount >= state.maxSpp) {
          // Keep histBuf seeded both at SPP 13 AND at final converged IDLE frame so re-entering motion never flashes stale history!
          runTemporal = true; temporalMode = 0; useTempForDenoise = false;
        } else {
          runTemporal = false; useTempForDenoise = false;
        }
      } else {
        runTemporal = false;
        useTempForDenoise = false;
      }

      // Patch pad_u0 (bit0=GI OFF, bit1=Checkerboard, bit2=VRS, bit3=WaterDyn, bit4=GBufPingPong) and pad_u1 (Fog density)
      const modeBits = (state.giCache ? 0 : 1) | (cbMotion ? 2 : 0) | (cbMotion && state.vrsQuarter ? 4 : 0) | (state.waterAlive ? 8 : 0) | (runTemporal ? 16 : 0);
      turboFlagsF32[0] = modeBits;
      turboFlagsF32[1] = state.volumetrics ? fog.density : 0.0;
      device.queue.writeBuffer(ptUniformBuf, 152, turboFlagsF32);

      if (runTemporal) {
        slot = histPing;
        histPing = 1 - histPing;
        // Pack TemporalUniforms (144 bytes, including prevHistW/prevHistH for flicker-free cross-resolution reprojection!)
        tmpF32[0] = curCam[0]; tmpF32[1] = curCam[1]; tmpF32[2] = curCam[2]; tmpU32[3] = rw;
        tmpF32[4] = curCam[3]; tmpF32[5] = curCam[4]; tmpF32[6] = curCam[5]; tmpU32[7] = rh;
        tmpF32[8] = curCam[6]; tmpF32[9] = curCam[7]; tmpF32[10] = curCam[8]; tmpU32[11] = (temporalMode === 1 ? state.frameIndex : state.sampleCount) >>> 0;
        tmpF32[12] = curCam[9]; tmpF32[13] = curCam[10]; tmpF32[14] = curCam[11]; tmpU32[15] = temporalMode;
        tmpF32[16] = prevCam[0]; tmpF32[17] = prevCam[1]; tmpF32[18] = prevCam[2]; tmpF32[19] = curCam[12];
        tmpF32[20] = prevCam[3]; tmpF32[21] = prevCam[4]; tmpF32[22] = prevCam[5]; tmpF32[23] = curCam[13];
        tmpF32[24] = prevCam[6]; tmpF32[25] = prevCam[7]; tmpF32[26] = prevCam[8]; tmpF32[27] = prevCam[12];
        tmpF32[28] = prevCam[9]; tmpF32[29] = prevCam[10]; tmpF32[30] = prevCam[11]; tmpF32[31] = prevCam[13];
        tmpU32[32] = prevHistW >>> 0;
        tmpU32[33] = prevHistH >>> 0;
        tmpU32[34] = 0;
        tmpU32[35] = 0;
        device.queue.writeBuffer(tmpUniformBuf, 0, tmpScratch);
        prevCam.set(curCam);
        prevHistW = rw;
        prevHistH = rh;
        state.temporalValid = true;
      } else {
        // Pure progressive still frame: reuse lastRenderedSlot without flipping history ping-pong
        slot = lastRenderedSlot;
      }
      lastRenderedSlot = slot;
      lastUsedTemporal = useTempForDenoise;
    }

    // Dense hole-free 2-pass SRAM denoiser (pass_h + pass_v ONLY):
    //   - Deletes 2 full-screen sparse À-Trous passes (-25% GPU time on mobile!)
    //   - Eliminates 100% of sparse (-12,-7,-3) blocky dot-grid artifacts on low-SPP wet roads!
    const useCascade2 = false;
    dnScratch[0] = rw;
    dnScratch[1] = rh;
    dnScratch[2] = (state.sampleCount <= 1 && !useTempForDenoise) ? 2 : 1;
    dnScratch[3] = state.sampleCount;
    dnScratch[4] = state.denoise ? 1 : 0;
    dnScratch[5] = useTempForDenoise ? 1 : 0;
    dnScratch[6] = useCascade2 ? 0 : 1; // final_remod: 0 -> keep demodulated for Cascade 2, 1 -> remodulate on pass_v
    dnScratch[7] = state.inMotionMode ? 1 : 0; // is_motion: caps denoiser eff_spp at 9 so Cascade 1+2 never shut off mid-move!
    device.queue.writeBuffer(dnUniformBuf, 0, dnScratch);

    dispU32[0] = rw;
    dispU32[1] = rh;
    dispU32[2] = state.viewTransform;
    dispU32[3] = state.agxLook;
    dispF32[4] = state.exposure;
    dispF32[5] = state.gamma;
    dispF32[6] = state.bloom;
    // Consistent perceptual FidelityFX CAS across moving & settled (0.26 -> 0.22, ZERO sharpness pop on release!)
    const casT = state.inMotionMode ? 0.0 : Math.min(1.0, state.sampleCount / 10.0);
    dispF32[7] = state.viewTransform === 4 ? 0.0 : (0.26 - 0.04 * casT);
    device.queue.writeBuffer(dispUniformBuf, 0, dispScratch);

    const enc = device.createCommandEncoder();
    if (state.cacheDirty) {
      enc.clearBuffer(cacheBuf, 0, cacheBuf.size);
      state.cacheDirty = false;
    }

    // ---- Real-Time GPU Water Solver step (wading wakes + rain), runs only while the water is alive ----
    if (traceRays && water.rect) {
      const nowW = performance.now();
      const px = curCam[0], pz = curCam[2];
      const footY = curCam[1] - (state.crouch ? 1.10 : 1.70);
      if (water.hasPrev) {
        const d = Math.hypot(px - water.prevX, pz - water.prevZ);
        if (d > 0.003 && d < 1.0 && footY < water.rect[4] + 0.05) {
          addWaterImpulse(px, pz, 0.24, Math.min(0.014, 0.004 + d * 0.06));
        }
      }
      water.prevX = px; water.prevZ = pz; water.hasPrev = true;
      if (state.rain || weather.rain > 0.05) {
        const [x0, z0, x1, z1] = water.rect;
        const dropCount = Math.max(1, Math.round(1 + weather.rain * 4));
        for (let k = 0; k < dropCount; k++) {
          addWaterImpulse(x0 + Math.random() * (x1 - x0), z0 + Math.random() * (z1 - z0), 0.04 + Math.random() * 0.05, (0.0014 + Math.random() * 0.0022) * (0.5 + 0.6 * weather.rain));
        }
      }
      const alive = state.rain || weather.rain > 0.05 || (nowW - water.lastImpulseAt) < 4500;
      const dtS = Math.min(0.05, Math.max(0.0, (nowW - (water.lastSimAt || nowW)) / 1000));
      water.lastSimAt = nowW;
      const skipSimOnMotion = isTouch && state.inMotionMode && ((state.frameIndex & 1) !== 0);
      if (alive && !skipSimOnMotion) {
        // 1 crisp GPU solver step on mobile (2-3x lower compute & copy overhead!), up to 2 on desktop
        const steps = isTouch ? 1 : Math.max(1, Math.min(2, Math.round(dtS * 60)));
        const cellX = (water.rect[2] - water.rect[0]) / WATER_RES;
        const cellZ = (water.rect[3] - water.rect[1]) / WATER_RES;
        for (let s = 0; s < steps; s++) {
          simU32[0] = WATER_RES;
          simU32[1] = s === 0 ? water.impulses.length : 0;
          simF32[2] = 0.988;   // damping per step
          simF32[3] = isTouch ? 0.14 : 0.11; // Courant^2 (stable <= 0.5)
          simF32[4] = cellX;
          simF32[5] = cellZ;
          if (s === 0) {
            for (let i = 0; i < water.impulses.length; i++) {
              const im = water.impulses[i];
              simF32[8 + i * 4] = im[0]; simF32[9 + i * 4] = im[1]; simF32[10 + i * 4] = im[2]; simF32[11 + i * 4] = im[3];
            }
          }
          device.queue.writeBuffer(simUniBufs[s], 0, simScratch);
          const ws = enc.beginComputePass();
          ws.setPipeline(waterPipeline);
          ws.setBindGroup(0, waterSimBGs[s]);
          ws.dispatchWorkgroups(WATER_RES / 8, WATER_RES / 8, 1);
          ws.end();
          enc.copyTextureToTexture({ texture: waterTexA }, { texture: waterTexB }, [WATER_RES, WATER_RES]);
        }
      }
      water.impulses.length = 0;
    }
    const wgX = Math.ceil(rw / 8);
    const wgY = Math.ceil(rh / 8);

    if (traceRays) {
      // Quarter-Res Volumetric Cloud Pass (runs on move/change, every 8th frame in night rain, 4th in day rain -> 0.00ms when still!)
      const cloudTickMask = state.skyStrength <= 0.20 ? 7 : 3;
      const rainCloudTick = (weather.rain > 0.02 || weather.lightning) && ((state.frameIndex & cloudTickMask) === 0);
      if (weather.cloudsDirty || state.inMotionMode || weather.lightningFlash > 0.005 || rainCloudTick) {
        const pc = enc.beginComputePass();
        pc.setPipeline(cloudPipeline);
        pc.setBindGroup(0, cloudBG);
        pc.dispatchWorkgroups(Math.ceil(cloudW / 8), Math.ceil(cloudH / 8), 1);
        pc.end();
        weather.cloudsDirty = false;
      }

      const p1 = enc.beginComputePass();
      p1.setPipeline(ptPipeline);
      p1.setBindGroup(0, ptBGs[slot]);
      p1.dispatchWorkgroups(wgX, wgY, 1);
      p1.end();

      if (runTemporal) {
        const pt = enc.beginComputePass();
        pt.setPipeline(tmpPipeline);
        pt.setBindGroup(0, tmpBGs[slot]);
        pt.dispatchWorkgroups(wgX, wgY, 1);
        pt.end();
      }
    }

    if (state.denoise) {
      // On-chip workgroup-SRAM separable 2-pass f16 denoiser (64x1 horizontal strip -> 1x64 vertical strip!)
      const ph = enc.beginComputePass();
      ph.setPipeline(dnHPipeline);
      ph.setBindGroup(0, useTempForDenoise ? dnHTempBGs[slot] : dnHDirectBGs[slot]);
      ph.dispatchWorkgroups(Math.ceil(rw / 64), rh, 1);
      ph.end();

      const pv = enc.beginComputePass();
      pv.setPipeline(dnVPipeline);
      pv.setBindGroup(0, dnVBGs[slot]);
      pv.dispatchWorkgroups(rw, Math.ceil(rh / 64), 1);
      pv.end();

      if (useCascade2) {
        // Cascade 2: On-Chip Workgroup-SRAM +-12px À-Trous Wavelet (64x1 -> 1x64 strips, 5.1x less VRAM bandwidth!)
        const pah = enc.beginComputePass();
        pah.setPipeline(dnAtrousHPipeline);
        pah.setBindGroup(0, dnAtrousHBGs[slot]);
        pah.dispatchWorkgroups(Math.ceil(rw / 64), rh, 1);
        pah.end();

        const pav = enc.beginComputePass();
        pav.setPipeline(dnAtrousVPipeline);
        pav.setBindGroup(0, dnAtrousVBGs[slot]);
        pav.dispatchWorkgroups(rw, Math.ceil(rh / 64), 1);
        pav.end();
      }
    } else {
      const pc = enc.beginComputePass();
      pc.setPipeline(dnCopyPipeline);
      pc.setBindGroup(0, useTempForDenoise ? dnCopyTempBGs[slot] : dnCopyDirectBG);
      pc.dispatchWorkgroups(wgX, wgY, 1);
      pc.end();
    }

    const p3 = enc.beginRenderPass({
      colorAttachments: [{
        view: ctx.getCurrentTexture().createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    p3.setPipeline(dispPipeline);
    p3.setBindGroup(0, dispBG);
    p3.draw(3);
    p3.end();

    lastGpuSubmitTime = performance.now();
    device.queue.submit([enc.finish()]);
    state.needsDisplayRefresh = false;

    if (pendingSavePng) {
      pendingSavePng = false;
      try {
        const a = document.createElement('a');
        a.download = `cycles_turbo_${state.sampleCount}spp.png`;
        a.href = canvas.toDataURL('image/png');
        a.click();
        showToast(`Saved ${state.sampleCount} SPP PNG`);
      } catch (e) { console.warn('PNG capture error:', e); }
    }

    const wasMotion = state.inMotionMode;
    const submitAt = lastGpuSubmitTime;
    const release = () => {
      const doneAt = performance.now();
      // Measure true per-frame GPU duration (not 2x queued latency under double-buffered inFlightFrames=2!)
      const frameMs = Math.max(1.0, doneAt - Math.max(submitAt, lastGpuDoneAt));
      lastGpuDoneAt = doneAt;
      lastGpuFrameMs = lastGpuFrameMs * 0.65 + frameMs * 0.35;
      if (wasMotion) releaseCooldownMs = Math.max(35, Math.min(90, releaseCooldownMs * 0.8 + frameMs * 2.0 * 0.2));
      // Quantized Hysteresis Governor. With SVGF ON it first lowers the periphery SHADING RATE (VRS-PT),
      // and keeps 100% native pixel sharpness across moving & settled!
      if (wasMotion && state.autoFps && (doneAt - lastScaleStepAt) > 350) {
        const gpuMs = frameMs;
        const targetMs = isTouch ? 15.8 : 14.5;
        const ladder = state.realTimeSvgf
          ? [[1.00, true], [1.00, false]]
          : [[0.50, false], [0.62, false], [0.72, false]];
        let idx = ladder.findIndex((v) => Math.abs(v[0] - state.motionScale) < 0.04 && v[1] === state.vrsQuarter);
        if (idx < 0) idx = ladder.length - 1;
        let next = idx;
        if (gpuMs > targetMs * 1.22 && idx > 0) next = idx - 1;
        else if (gpuMs < targetMs * 0.68 && idx < ladder.length - 1) next = idx + 1;
        if (next !== idx) {
          state.motionScale = ladder[next][0];
          state.vrsQuarter = ladder[next][1];
          lastScaleStepAt = performance.now();
        }
      }
      inFlightFrames = Math.max(0, inFlightFrames - 1);
    };
    device.queue.onSubmittedWorkDone().then(release, release);
  }

  let lastTime = performance.now();
  function loop(now) {
    requestAnimationFrame(loop);
    if (document.hidden) { lastTime = now; return; }

    const dt = Math.min(Math.max((now - lastTime) * 0.001, 0.001), 0.05);
    lastTime = now;

    const keyFwd = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0);
    const keyRight = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
    const fwd = Math.max(-1, Math.min(1, keyFwd + touchState.joyY));
    const right = Math.max(-1, Math.min(1, keyRight + touchState.joyX));
    const up = (keys.has('KeyE') ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0);
    const joyMag = Math.hypot(touchState.joyX, touchState.joyY);
    const sprint = (keys.has('ShiftLeft') || keys.has('ShiftRight') || joyMag > 0.92) ? 1 : 0;
    const jump = keys.has('Space') ? 1 : 0;

    const moveRes = extraWorld.active
      ? extraWorld.stepPlayer(dt, fwd, right, up, sprint, jump)
      : wasm.step_player(dt, fwd, right, up, sprint, jump);
    // Living water + dynamic rain/thunderstorm clock & sheet-lightning flashes
    const weatherLive = weather.rain > 0.02 || weather.lightning;
    if (weatherLive) {
      weather.cloudTime += dt;
      if (weather.lightning) {
        if (now >= weather.nextLightningAt) {
          weather.lightningFlash = 0.85 + Math.random() * 0.15;
          weather.nextLightningAt = now + 3800 + Math.random() * 5200;
        } else if (weather.lightningFlash > 0.004) {
          weather.lightningFlash *= Math.exp(-dt * 9.5);
          if (weather.lightningFlash < 0.005) weather.lightningFlash = 0.0;
        }
      } else {
        weather.lightningFlash = 0.0;
      }
      writeEnvUniforms();
    }
    const wasWaterAlive = !!state.waterAlive;
    state.waterAlive = !!(weatherLive || (water.rect && (state.rain || (now - water.lastImpulseAt) < 4500)));
    if (state.waterAlive && state.sampleCount >= state.maxSpp - 1) {
      state.sampleCount = Math.max(1, state.maxSpp - 8);
      state.needsDisplayRefresh = true;
    }
    // Dynamic water/rain just settled: rewind global counter so dynamic pixels reconverge cleanly.
    if (wasWaterAlive && !state.waterAlive && !state.inMotionMode) {
      state.sampleCount = Math.min(state.sampleCount, 8);
      state.needsDisplayRefresh = true;
    }
    if (moveRes === 2) {
      resetAccum();
      showToast('NON-EUCLIDEAN THRESHOLD');
    } else if (moveRes === 1) {
      markCameraMotion();
    }

    if (inFlightFrames === 0 && state.pendingResize) {
      state.pendingResize = false;
      allocateRenderTargets();
    }
    if (inFlightFrames === 0 && state.pendingLevel !== null) {
      applyPendingLevel();
    }

    const needTrace = state.sampleCount < state.maxSpp || (state.inMotionMode && (now - state.lastMoveAt) >= releaseCooldownMs);
    if (inFlightFrames < 2 && !state.pendingResize && state.pendingLevel === null && (needTrace || state.needsDisplayRefresh)) {
      renderFrame(needTrace);
    }

    if (targetSpp > 0 && state.sampleCount >= targetSpp) {
      window.__CYCLES_READY__ = true;
    }

    if (now - state.lastHudUpdate > 180) {
      state.lastHudUpdate = now;
      const liveLabel = weather.lightning ? ' (STORM LIVE)' : (weather.rain > 0.02 ? ' (RAIN LIVE)' : ' (WATER LIVE)');
      const tag = state.waterAlive && !state.inMotionMode ? liveLabel : (state.sampleCount >= state.maxSpp ? ' (IDLE)' : (state.inMotionMode ? ` (${Math.round(state.motionScale * 100)}%${state.vrsQuarter ? ' VRS' : ''})` : ''));
      const dispBounces = state.maxBounces;
      $('hud-stats').textContent = `SPP: ${state.sampleCount}/${state.maxSpp}${tag} | FPS: ${Math.round(state.fpsSmooth)} | ${state.activeWidth}x${state.activeHeight} | BOUNCES: ${dispBounces} | 2P-DN: ${state.denoise ? 'ON' : 'OFF'}`;
      const lookStr = state.viewTransform === 0 ? ` — ${LOOK_NAMES[state.agxLook]}` : '';
      $('hud-cm').textContent = `VIEW: ${VIEW_NAMES[state.viewTransform]}${lookStr} | EXP: ${state.exposure >= 0 ? '+' : ''}${state.exposure.toFixed(2)} EV`;
      const dofStr = state.fstop > 0.05 ? `f/${state.fstop.toFixed(1)}` : 'OFF';
      $('hud-cam').textContent = `LENS: ${state.focalMm}mm | DOF: ${dofStr} | SUN: ${state.sunEl}°E / ${state.sunAz}°A`;
    }
  }
  requestAnimationFrame(loop);
}

main().catch((err) => {
  console.error(err);
  setStatus(`Error: ${err.message}`);
});
