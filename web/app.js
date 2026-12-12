// CYCLES WALK — WebGPU Host driving our compiled Rust WASM Core + 1:1 Blender 5.3.1 WGSL Shaders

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

const LEVEL_META = [
  {
    name: 'BRUTALIST ATRIUM',
    toast: 'World 1 · Brutalist Atrium & Tadao Ando Courtyard',
    views: ['F1 · Atrium', 'F2 · Courtyard', 'F3 · Mezzanine', 'F4 · Optical BSDF'],
    focals: [24, 24, 28, 20],
    sunEl: 58, sunAz: 215, sunStrength: 7.5, skyStrength: 1.35,
  },
  {
    name: 'BACKROOMS LEVEL 0 ∞',
    toast: 'World 2 · Backrooms Level 0 (Infinite Yellow Maze)',
    views: ['F1 · Yellow Hall', 'F2 · Office Corridor', 'F3 · Dark Alcove', 'F4 · Low Carpet'],
    focals: [22, 24, 22, 20],
    sunEl: 45, sunAz: 200, sunStrength: 0.0, skyStrength: 0.0,
  },
  {
    name: 'DREAMCORE POOLROOMS ∞',
    toast: 'World 3 · Dreamcore Poolrooms (Infinite Water Tunnel)',
    views: ['F1 · Ceramic Atrium', 'F2 · Infinite Arches', 'F3 · Ceiling Stairs', 'F4 · Wading View'],
    focals: [22, 24, 20, 22],
    sunEl: 64, sunAz: 195, sunStrength: 7.5, skyStrength: 1.45,
  },
  {
    name: 'SURREAL PALAZZO ∞',
    toast: 'World 4 · Surreal Palazzo (Step Through Freestanding Arch)',
    views: ['F1 · Checkered Plaza', 'F2 · Cobalt Colonnade', 'F3 · Escher Balcony', 'F4 · Terracotta Arcade'],
    focals: [22, 22, 22, 24],
    sunEl: 24, sunAz: 235, sunStrength: 8.5, skyStrength: 1.25,
  },
  {
    name: 'GOTHIC CRYPT ∞',
    toast: 'World 5 · Gothic Cloister & Endless Crypt (Dark Fantasy)',
    views: ['F1 · Moonlit Cloister', 'F2 · Endless Crypt ∞', 'F3 · Ruined Overlook', 'F4 · Stone Arcade'],
    focals: [22, 22, 22, 24],
    sunEl: 11, sunAz: 210, sunStrength: 0.45, skyStrength: 0.22,
  },
];

async function main() {
  const params = new URLSearchParams(window.location.search);
  const initLevel = params.has('level') ? Math.max(0, Math.min(4, parseInt(params.get('level'), 10) || 0)) : 0;
  const initView = params.has('view') ? parseInt(params.get('view'), 10) : 0;
  const initMonoliths = params.get('monoliths') === '1';
  const hideHud = params.get('hud') === '0';
  const fixedScale = params.has('scale') ? parseFloat(params.get('scale')) : null;
  const targetSpp = params.has('spp') ? parseInt(params.get('spp'), 10) : 0;
  const initViewTransform = params.has('vt') ? parseInt(params.get('vt'), 10) : 0;

  if (!navigator.gpu) {
    setStatus('WebGPU not supported in this browser. Open in Chrome or Edge.');
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    setStatus('No WebGPU GPU adapter found.');
    return;
  }
  const adapterInfo = adapter.info || {};
  const gpuLabel = adapterInfo.description || adapterInfo.architecture || adapterInfo.vendor || 'WebGPU Hardware GPU';

  const device = await adapter.requestDevice();

  // 1. Load compiled Rust WASM core (SAH BVH + Architectural World + OCIO LUT Parser + Physics)
  setStatus('Loading Rust WASM core (cycles_walk_core.wasm)...');
  const wasmResp = await fetch('./cycles_walk_core.wasm');
  const wasmBytes = await wasmResp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const wasm = instance.exports;
  const mem = () => new Uint8Array(wasm.memory.buffer);

  const t0 = performance.now();
  wasm.engine_init();
  if (initLevel !== 0) wasm.load_level(initLevel);
  wasm.apply_bookmark(initView);
  let triCount = wasm.tri_count();
  let bvhCount = wasm.bvh_count();
  console.log(`Rust WASM built SAH BVH (L${initLevel}): ${triCount} tris -> ${bvhCount} nodes in ${(performance.now() - t0).toFixed(1)}ms`);

  // Helper: copy slice from WASM linear memory to GPU Storage Buffer
  function uploadWasmBuffer(ptr, byteLen, usage, label) {
    const aligned = (byteLen + 3) & ~3;
    const buf = device.createBuffer({ label, size: Math.max(aligned, 128), usage: usage | GPUBufferUsage.COPY_DST });
    if (byteLen > 0) device.queue.writeBuffer(buf, 0, mem(), ptr, byteLen);
    return buf;
  }

  let bvhBuf, triBuf, matBuf, lightBuf, sphereBuf;
  function uploadSceneBuffers() {
    if (bvhBuf) { bvhBuf.destroy(); triBuf.destroy(); matBuf.destroy(); lightBuf.destroy(); sphereBuf.destroy(); }
    bvhBuf    = uploadWasmBuffer(wasm.bvh_ptr(),    wasm.bvh_bytes(),    GPUBufferUsage.STORAGE, 'BvhNodes');
    triBuf    = uploadWasmBuffer(wasm.tri_ptr(),    wasm.tri_bytes(),    GPUBufferUsage.STORAGE, 'Triangles');
    matBuf    = uploadWasmBuffer(wasm.mat_ptr(),    wasm.mat_bytes(),    GPUBufferUsage.STORAGE, 'Materials');
    lightBuf  = uploadWasmBuffer(wasm.light_ptr(),  wasm.light_bytes(),  GPUBufferUsage.STORAGE, 'Lights');
    sphereBuf = uploadWasmBuffer(wasm.sphere_ptr(), wasm.sphere_bytes(), GPUBufferUsage.STORAGE, 'Spheres');
  }
  uploadSceneBuffers();

  // 2. Parse Blender 5.3.1 OCIO LUTs sequentially (low peak RAM for iOS WebKit Jetsam!)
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
      label,
      size: [dim, dim, dim],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: tex },
      bytes,
      { bytesPerRow: dim * 8, rowsPerImage: dim },
      [dim, dim, dim],
    );
    return tex.createView();
  }

  function createLut1D(label, len, bytes) {
    const tex = device.createTexture({
      label,
      size: [len, 1, 1],
      dimension: '2d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: tex },
      bytes,
      { bytesPerRow: len * 8, rowsPerImage: 1 },
      [len, 1, 1],
    );
    return tex.createView();
  }

  // Load AgX LUT first, upload immediately, let JS GC release the text string
  const agxLut = parseLutInWasm(await loadText('../assets/luts/AgX_Base_sRGB.cube'), 'parse_cube_lut');
  const lutAgxView = createLut3D('AgX_Base_sRGB', agxLut.dim, agxLut.data);
  const fcLut = parseLutInWasm(await loadText('../assets/luts/AgX_False_Color.spi1d'), 'parse_spi1d_lut');
  const lutFcView = createLut1D('AgX_False_Color', fcLut.dim, fcLut.data);

  // Lazy-load 5.7 MB pbrNeutral.cube only when user selects Khronos PBR Neutral (saves ~30 MB peak RAM on iOS!)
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

  const [ptWgsl, dnWgsl, dispWgsl] = await Promise.all([
    loadText('../shaders/pathtrace.wgsl'),
    loadText('../shaders/denoise.wgsl'),
    loadText('../shaders/display.wgsl'),
  ]);

  const lutSampler = device.createSampler({
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
    magFilter: 'linear', minFilter: 'linear',
  });

  // 1x1 transparent dummy HUD texture (display.wgsl keeps 1:1 native compatibility; HTML HUD floats at native DPI)
  const dummyHudTex = device.createTexture({
    size: [1, 1, 1], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture: dummyHudTex }, new Uint8Array([0, 0, 0, 0]), { bytesPerRow: 4 }, [1, 1, 1]);
  const dummyHudView = dummyHudTex.createView();

  // 3. Configure Canvas & Compile 1:1 WGSL Shaders
  setStatus('Compiling 1:1 Cycles WGSL compute shaders...');
  const canvas = $('viewport');
  const ctx = canvas.getContext('webgpu');
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: canvasFormat, alphaMode: 'opaque' });

  const ptModule   = device.createShaderModule({ label: 'pathtrace.wgsl', code: ptWgsl });
  const dnModule   = device.createShaderModule({ label: 'denoise.wgsl',   code: dnWgsl });
  const dispModule = device.createShaderModule({ label: 'display.wgsl',   code: dispWgsl });

  const ptPipeline   = device.createComputePipeline({ layout: 'auto', compute: { module: ptModule, entryPoint: 'main' } });
  const dnPipeline   = device.createComputePipeline({ layout: 'auto', compute: { module: dnModule, entryPoint: 'main' } });
  const dispPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: dispModule, entryPoint: 'vs_main' },
    fragment: { module: dispModule, entryPoint: 'fs_main', targets: [{ format: canvasFormat }] },
    primitive: { topology: 'triangle-list' },
  });

  const ptUniformBuf   = device.createBuffer({ size: wasm.uniforms_bytes(), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const dnUniformBufs  = [0, 1, 2].map(() => device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  const dispUniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const isTouch = isIOS || window.matchMedia('(pointer: coarse)').matches;
  if (isTouch) document.body.classList.add('touch-device');

  // Engine Interactive State (stock 3-pass Cycles tuned for mobile & desktop)
  const initMeta = LEVEL_META[initLevel];
  const state = {
    level: initLevel,
    viewIdx: initView,
    pendingLevel: null,
    viewTransform: initViewTransform,
    agxLook: 1, // Punchy
    exposure: 0.15,
    gamma: 1.0,
    bloom: isTouch ? 0.045 : 0.055,
    maxBounces: isTouch ? 6 : 8,
    maxSpp: targetSpp > 0 ? targetSpp : (isTouch ? 96 : 256),
    renderScale: fixedScale ?? (isTouch ? 0.75 : 0.85),
    adaptiveThreshold: isTouch ? 0.025 : 0.015, // 1:1 Blender Cycles Adaptive Sampling Noise Threshold!
    filterGlossy: 0.40,                         // 1:1 Blender Cycles indirect glossy roughness clamp!
    motionHalfRes: isTouch, // 1:1 Blender Cycles Viewport Pixel Size (2x while moving -> full crisp res when still!)
    denoise: true,
    showMonoliths: initMonoliths,
    lightMask: 0b0111, // Sky/Sun + Ceiling LEDs + Warm Cove Bar ON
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
  };

  let accumBuf, albedoBuf, normalBuf, dnABuf, dnBBuf;
  let ptBG, dnBGs, dispBG, dispBG_B, dispRawBG;

  function rebuildDispBG() {
    if (!dnABuf || !dnBBuf || !accumBuf) return;
    const mkDisp = (srcBuf) => device.createBindGroup({
      layout: dispPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dispUniformBuf } },
        { binding: 1, resource: { buffer: srcBuf } },
        { binding: 2, resource: lutAgxView },
        { binding: 3, resource: lutPbrView },
        { binding: 4, resource: lutFcView },
        { binding: 5, resource: lutSampler },
        { binding: 6, resource: dummyHudView },
        { binding: 7, resource: lutSampler },
      ],
    });
    dispBG = mkDisp(dnABuf);
    dispBG_B = mkDisp(dnBBuf);
    dispRawBG = mkDisp(accumBuf);
  }

  function rebuildPtBG() {
    if (!accumBuf) return;
    ptBG = device.createBindGroup({
      layout: ptPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ptUniformBuf } },
        { binding: 1, resource: { buffer: bvhBuf } },
        { binding: 2, resource: { buffer: triBuf } },
        { binding: 3, resource: { buffer: matBuf } },
        { binding: 4, resource: { buffer: lightBuf } },
        { binding: 5, resource: { buffer: sphereBuf } },
        { binding: 6, resource: { buffer: accumBuf } },
        { binding: 7, resource: { buffer: albedoBuf } },
        { binding: 8, resource: { buffer: normalBuf } },
      ],
    });
  }

  function allocateRenderTargets() {
    const dpr = isTouch ? Math.min(window.devicePixelRatio || 1, 1.5) : Math.min(window.devicePixelRatio || 1, 1.25);
    const maxDim = isTouch ? 840 : 1440;
    let w = Math.max(64, Math.floor(window.innerWidth * dpr * state.renderScale));
    let h = Math.max(64, Math.floor(window.innerHeight * dpr * state.renderScale));
    if (Math.max(w, h) > maxDim) {
      const s = maxDim / Math.max(w, h);
      w = Math.max(64, Math.floor(w * s));
      h = Math.max(64, Math.floor(h * s));
    }
    // Keep even dimensions so 2x motion half-res has the EXACT same aspect ratio (zero zoom shift!)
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
    state.needsDisplayRefresh = true;

    if (accumBuf) { accumBuf.destroy(); albedoBuf.destroy(); normalBuf.destroy(); dnABuf.destroy(); dnBBuf.destroy(); }
    const bytes = w * h * 16;
    const mk = (l) => device.createBuffer({ label: l, size: bytes, usage: GPUBufferUsage.STORAGE });
    accumBuf  = mk('AccumBuf');
    albedoBuf = mk('AlbedoBuf');
    normalBuf = mk('NormalBuf');
    dnABuf    = mk('DenoiseA');
    dnBBuf    = mk('DenoiseB');

    rebuildPtBG();

    const pairs = [[accumBuf, dnABuf], [dnABuf, dnBBuf], [dnBBuf, dnABuf]];
    dnBGs = pairs.map(([src, dst], i) => device.createBindGroup({
      layout: dnPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dnUniformBufs[i] } },
        { binding: 1, resource: { buffer: src } },
        { binding: 2, resource: { buffer: albedoBuf } },
        { binding: 3, resource: { buffer: normalBuf } },
        { binding: 4, resource: { buffer: dst } },
      ],
    }));

    rebuildDispBG();
  }

  allocateRenderTargets();
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(allocateRenderTargets, isTouch ? 120 : 40);
  });

  // Sync Rust camera, sun & Cycles sampling state
  function syncWasmParams() {
    wasm.set_camera_lens(state.focalMm, state.fstop, state.focusDist);
    wasm.set_player_modes(state.flyMode ? 1 : 0, state.crouch ? 1 : 0);
    wasm.set_sun(state.sunEl, state.sunAz, state.sunAngle, state.sunStrength, state.skyStrength);
    wasm.set_cycles_sampling(state.adaptiveThreshold, state.filterGlossy);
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
  if ($('m-btn-spheres')) {
    $('m-btn-spheres').addEventListener('click', () => {
      $('btn-monoliths').click();
      $('m-btn-spheres').classList.toggle('active', state.showMonoliths);
    });
    $('m-btn-spheres').classList.toggle('active', state.showMonoliths);
  }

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
  $('btn-motion-scale').classList.toggle('active', state.motionHalfRes);
  $('btn-motion-scale').textContent = `2× Motion Scale: ${state.motionHalfRes ? 'ON' : 'OFF'}`;
  $('btn-motion-scale').addEventListener('click', () => {
    state.motionHalfRes = !state.motionHalfRes;
    $('btn-motion-scale').classList.toggle('active', state.motionHalfRes);
    $('btn-motion-scale').textContent = `2× Motion Scale: ${state.motionHalfRes ? 'ON' : 'OFF'}`;
    resetAccum();
  });

  const PRESETS = {
    fast:     { renderScale: 0.55, maxBounces: 4, maxSpp: 64,  bloom: 0.035, adaptiveThreshold: 0.035 },
    balanced: { renderScale: 0.75, maxBounces: 6, maxSpp: 96,  bloom: 0.045, adaptiveThreshold: 0.025 },
    high:     { renderScale: 0.90, maxBounces: 8, maxSpp: 256, bloom: 0.055, adaptiveThreshold: 0.010 },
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
      allocateRenderTargets();
      showToast(`Preset: ${btn.textContent}`);
    });
  });

  function resetAccum() { state.sampleCount = 0; state.needsDisplayRefresh = true; }
  function markCameraMotion() { state.sampleCount = 0; state.lastMoveAt = performance.now(); state.needsDisplayRefresh = true; }
  function touchDisplay() { state.needsDisplayRefresh = true; }
  if (state.viewTransform === 1) ensurePbrLut();

  function syncLevelUI() {
    const meta = LEVEL_META[state.level];
    $('hud-title').textContent = `CYCLES WALK — ${meta.name}`;
    $('hud-gpu').textContent = `RUST WASM BVH (${triCount} TRIS / ${bvhCount} NODES) · ${gpuLabel}`;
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
    wasm.load_level(lvl);
    triCount = wasm.tri_count();
    bvhCount = wasm.bvh_count();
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
    resetAccum();
    console.log(`Switched to L${lvl} (${meta.name}): ${triCount} tris -> ${bvhCount} nodes in ${(performance.now() - tStart).toFixed(1)}ms`);
    showToast(meta.toast);
  }

  function requestLevelSwitch(lvl) {
    const clamped = ((lvl % LEVEL_META.length) + LEVEL_META.length) % LEVEL_META.length;
    state.pendingLevel = clamped;
    state.needsDisplayRefresh = true;
  }

  document.querySelectorAll('[data-lvl]').forEach((btn) => {
    btn.addEventListener('click', () => requestLevelSwitch(parseInt(btn.dataset.lvl, 10)));
  });

  $('m-btn-view').addEventListener('click', () => {
    const nextIdx = (state.viewIdx + 1) % 4;
    const btn = $(`bm-${nextIdx}`);
    if (btn) btn.click();
  });

  document.querySelectorAll('[data-bm]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = parseInt(btn.dataset.bm, 10);
      state.viewIdx = idx;
      wasm.apply_bookmark(idx);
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
    allocateRenderTargets();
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
    $('btn-denoise').textContent = `Denoiser [N]: ${state.denoise ? 'ON' : 'OFF'}`;
    touchDisplay();
  });
  $('btn-monoliths').addEventListener('click', () => {
    state.showMonoliths = !state.showMonoliths;
    $('btn-monoliths').classList.toggle('active', state.showMonoliths);
    $('btn-monoliths').textContent = `BSDF Study [V]: ${state.showMonoliths ? 'ON' : 'OFF'}`;
    resetAccum();
  });
  $('rng-el').addEventListener('input', (e) => {
    state.sunEl = parseFloat(e.target.value);
    $('val-el').textContent = `${state.sunEl}°`;
    syncWasmParams(); resetAccum();
  });
  $('rng-az').addEventListener('input', (e) => {
    state.sunAz = parseFloat(e.target.value);
    $('val-az').textContent = `${state.sunAz}°`;
    syncWasmParams(); resetAccum();
  });
  $('rng-sang').addEventListener('input', (e) => {
    state.sunAngle = parseFloat(e.target.value);
    $('val-sang').textContent = `${state.sunAngle.toFixed(1)}°`;
    syncWasmParams(); resetAccum();
  });
  document.querySelectorAll('[data-lbit]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const bit = parseInt(btn.dataset.lbit, 10);
      state.lightMask ^= bit;
      btn.classList.toggle('active', (state.lightMask & bit) !== 0);
      resetAccum();
    });
  });
  $('rng-focal').addEventListener('input', (e) => {
    state.focalMm = parseFloat(e.target.value);
    $('val-focal').textContent = `${state.focalMm} mm`;
    syncWasmParams(); resetAccum();
  });
  $('rng-fstop').addEventListener('input', (e) => {
    state.fstop = parseFloat(e.target.value);
    $('val-fstop').textContent = state.fstop > 0.05 ? `f/${state.fstop.toFixed(1)}` : 'OFF';
    syncWasmParams(); resetAccum();
  });
  $('rng-focus').addEventListener('input', (e) => {
    state.focusDist = parseFloat(e.target.value);
    $('val-focus').textContent = `${state.focusDist.toFixed(1)} m`;
    syncWasmParams(); resetAccum();
  });
  $('btn-fly').addEventListener('click', () => {
    state.flyMode = !state.flyMode;
    $('btn-fly').classList.toggle('active', state.flyMode);
    $('btn-fly').textContent = `Fly Mode [F]: ${state.flyMode ? 'ON' : 'OFF'}`;
    syncWasmParams();
  });

  function savePng() {
    renderFrame(false);
    const a = document.createElement('a');
    a.download = `cycles_walk_${state.sampleCount}spp.png`;
    a.href = canvas.toDataURL('image/png');
    a.click();
    showToast(`Saved ${state.sampleCount} SPP PNG`);
  }
  $('btn-png').addEventListener('click', savePng);

  // Pointer lock (desktop) + Multi-touch Joystick & Touch-Look (mobile)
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
      wasm.rotate_camera(e.movementX * 0.0022, e.movementY * 0.0022);
      markCameraMotion();
    }
  });

  // Mobile Left Virtual Joystick (analog walking + outer-ring sprint)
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
    if (dist > maxR) {
      dx = (dx / dist) * maxR;
      dy = (dy / dist) * maxR;
    }
    joyKnob.style.transform = `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`;
    const normX = dx / maxR;
    const normY = -dy / maxR; // up on screen = forward (+1)
    touchState.joyX = Math.abs(normX) < 0.08 ? 0 : normX;
    touchState.joyY = Math.abs(normY) < 0.08 ? 0 : normY;
  }

  function resetJoystick() {
    touchState.joyId = null;
    touchState.joyX = 0;
    touchState.joyY = 0;
    joyKnob.style.transform = 'translate(-50%, -50%)';
  }

  joyBase.addEventListener('touchstart', (e) => {
    e.preventDefault();
    document.body.classList.add('touch-device');
    if (touchState.joyId === null && e.changedTouches.length > 0) {
      const t = e.changedTouches[0];
      touchState.joyId = t.identifier;
      updateJoystick(t.clientX, t.clientY);
    }
  }, { passive: false });

  joyBase.addEventListener('touchmove', (e) => {
    e.preventDefault();
    for (const t of e.changedTouches) {
      if (t.identifier === touchState.joyId) {
        updateJoystick(t.clientX, t.clientY);
        break;
      }
    }
  }, { passive: false });

  joyBase.addEventListener('touchend', (e) => {
    for (const t of e.changedTouches) {
      if (t.identifier === touchState.joyId) resetJoystick();
    }
  });
  joyBase.addEventListener('touchcancel', resetJoystick);

  // Mobile Touch-Drag on Canvas to Look Around (works simultaneously with left thumb joystick!)
  canvas.addEventListener('touchstart', (e) => {
    e.preventDefault();
    document.body.classList.add('touch-device');
    for (const t of e.changedTouches) {
      if (touchState.lookId === null && t.identifier !== touchState.joyId) {
        touchState.lookId = t.identifier;
        touchState.lookLastX = t.clientX;
        touchState.lookLastY = t.clientY;
        break;
      }
    }
  }, { passive: false });

  canvas.addEventListener('touchmove', (e) => {
    e.preventDefault();
    for (const t of e.changedTouches) {
      if (t.identifier === touchState.lookId) {
        const dx = t.clientX - touchState.lookLastX;
        const dy = t.clientY - touchState.lookLastY;
        touchState.lookLastX = t.clientX;
        touchState.lookLastY = t.clientY;
        wasm.rotate_camera(dx * 0.0048, dy * 0.0048);
        markCameraMotion();
        break;
      }
    }
  }, { passive: false });

  const endLook = (e) => {
    for (const t of e.changedTouches) {
      if (t.identifier === touchState.lookId) touchState.lookId = null;
    }
  };
  canvas.addEventListener('touchend', endLook);
  canvas.addEventListener('touchcancel', endLook);
  window.addEventListener('keydown', (e) => {
    keys.add(e.code);
    if (e.code === 'Tab') { e.preventDefault(); $('panel-right').classList.toggle('collapsed'); }
    else if (e.code === 'KeyH') { state.hudVisible = !state.hudVisible; syncHudVisibility(); }
    else if (e.code === 'KeyV') { $('btn-monoliths').click(); }
    else if (e.code === 'KeyN') { $('btn-denoise').click(); }
    else if (e.code === 'KeyF') { $('btn-fly').click(); }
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
      const idx = parseInt(e.code[1], 10) - 1;
      document.querySelector(`[data-bm="${idx}"]`).click();
    } else if (e.code === 'F12') { e.preventDefault(); savePng(); }
    else if (e.code === 'Digit1' || e.code === 'Digit2' || e.code === 'Digit3' || e.code === 'Digit4') {
      const bit = 1 << (parseInt(e.code[5], 10) - 1);
      document.querySelector(`[data-lbit="${bit}"]`).click();
    } else if (e.code === 'ArrowUp') { state.sunEl = Math.min(85, state.sunEl + 4); $('rng-el').value = state.sunEl; $('val-el').textContent = `${state.sunEl}°`; syncWasmParams(); resetAccum(); }
    else if (e.code === 'ArrowDown') { state.sunEl = Math.max(8, state.sunEl - 4); $('rng-el').value = state.sunEl; $('val-el').textContent = `${state.sunEl}°`; syncWasmParams(); resetAccum(); }
    else if (e.code === 'ArrowLeft') { state.sunAz = (state.sunAz + 350) % 360; $('rng-az').value = state.sunAz; $('val-az').textContent = `${state.sunAz}°`; syncWasmParams(); resetAccum(); }
    else if (e.code === 'ArrowRight') { state.sunAz = (state.sunAz + 10) % 360; $('rng-az').value = state.sunAz; $('val-az').textContent = `${state.sunAz}°`; syncWasmParams(); resetAccum(); }
    else if (e.code === 'BracketLeft') { requestLevelSwitch(state.level - 1); }
    else if (e.code === 'BracketRight') { requestLevelSwitch(state.level + 1); }
    else if (e.code === 'Equal') { state.exposure = Math.min(2.5, state.exposure + 0.15); $('rng-exp').value = state.exposure; $('val-exp').textContent = `${state.exposure >= 0 ? '+' : ''}${state.exposure.toFixed(2)} EV`; touchDisplay(); }
    else if (e.code === 'Minus') { state.exposure = Math.max(-2.5, state.exposure - 0.15); $('rng-exp').value = state.exposure; $('val-exp').textContent = `${state.exposure >= 0 ? '+' : ''}${state.exposure.toFixed(2)} EV`; touchDisplay(); }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));

  syncLevelUI();
  $('loading').classList.add('hidden');

  const dnScratch = new Uint32Array(8);
  const dispScratch = new ArrayBuffer(32);
  const dispU32 = new Uint32Array(dispScratch);
  const dispF32 = new Float32Array(dispScratch);

  let gpuBusy = false;
  let lastHudUpdate = 0;
  let lastRenderTime = performance.now();

  function renderFrame(traceRays) {
    if (gpuBusy) return;
    gpuBusy = true;

    const nowMs = performance.now();
    const isMoving = (nowMs - state.lastMoveAt) < 220;
    const wantMotionMode = state.motionHalfRes && isMoving && targetSpp === 0;

    // Seamless switch between 2x half-res interactive navigation (4x fewer pixels!) and full-res settled Cycles
    if (wantMotionMode !== state.inMotionMode) {
      state.inMotionMode = wantMotionMode;
      state.sampleCount = 0;
    }

    const rw = state.inMotionMode ? Math.max(64, state.width >> 1) : state.width;
    const rh = state.inMotionMode ? Math.max(64, state.height >> 1) : state.height;
    state.activeWidth = rw;
    state.activeHeight = rh;

    // 3 bounces while walking/turning in motion mode (keeps glass see-through at 2x ray speed!), full maxBounces when still
    const activeBounces = state.inMotionMode ? Math.min(state.maxBounces, 3) : state.maxBounces;
    const spp = traceRays ? (targetSpp > 0 ? Math.min(4, Math.max(1, targetSpp - state.sampleCount)) : 1) : 0;
    if (traceRays) {
      // Measure TRUE rendered FPS (not skipped rAF ticks!)
      const renderDt = (nowMs - lastRenderTime) * 0.001;
      lastRenderTime = nowMs;
      if (renderDt > 0.002 && renderDt < 0.5) {
        const instFps = Math.min(120, 1.0 / renderDt);
        state.fpsSmooth = state.fpsSmooth * 0.80 + instFps * 0.20;
      }

      state.frameIndex = (state.frameIndex + 1) >>> 0;
      state.sampleCount += spp;

      const uPtr = wasm.prepare_uniforms(
        rw, rh, state.frameIndex, state.sampleCount,
        activeBounces, spp, state.lightMask, state.showMonoliths ? 1 : 0,
      );
      device.queue.writeBuffer(ptUniformBuf, 0, mem(), uPtr, wasm.uniforms_bytes());
    }

    const runDenoise = state.denoise;
    // 2 fast À-Trous passes ([1, 2]) during half-res motion (~6x faster denoiser!), full 3 passes ([1, 2, 4]) when settled
    const dnPasses = !runDenoise ? 0 : (state.inMotionMode ? 2 : 3);
    if (dnPasses > 0) {
      const steps = state.inMotionMode ? [1, 2, 4] : (state.sampleCount <= 1 ? [1, 2, 5] : [1, 2, 4]);
      for (let i = 0; i < dnPasses; i++) {
        dnScratch[0] = rw;
        dnScratch[1] = rh;
        dnScratch[2] = steps[i];
        dnScratch[3] = state.sampleCount;
        dnScratch[4] = 1;
        device.queue.writeBuffer(dnUniformBufs[i], 0, dnScratch);
      }
    }

    dispU32[0] = rw;
    dispU32[1] = rh;
    dispU32[2] = state.viewTransform;
    dispU32[3] = state.agxLook;
    dispF32[4] = state.exposure;
    dispF32[5] = state.gamma;
    dispF32[6] = state.inMotionMode ? 0.0 : state.bloom; // Skip bloom taps during fast motion for extra FPS!
    dispU32[7] = 0;
    device.queue.writeBuffer(dispUniformBuf, 0, dispScratch);

    const enc = device.createCommandEncoder();
    const wgX = Math.ceil(rw / 8);
    const wgY = Math.ceil(rh / 8);

    if (traceRays) {
      const p1 = enc.beginComputePass();
      p1.setPipeline(ptPipeline);
      p1.setBindGroup(0, ptBG);
      p1.dispatchWorkgroups(wgX, wgY, 1);
      p1.end();
    }

    for (let i = 0; i < dnPasses; i++) {
      const pd = enc.beginComputePass();
      pd.setPipeline(dnPipeline);
      pd.setBindGroup(0, dnBGs[i]);
      pd.dispatchWorkgroups(wgX, wgY, 1);
      pd.end();
    }

    const activeDispBG = dnPasses === 0 ? dispRawBG : (dnPasses === 2 ? dispBG_B : dispBG);
    const p3 = enc.beginRenderPass({
      colorAttachments: [{
        view: ctx.getCurrentTexture().createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    p3.setPipeline(dispPipeline);
    p3.setBindGroup(0, activeDispBG);
    p3.draw(3);
    p3.end();

    device.queue.submit([enc.finish()]);
    state.needsDisplayRefresh = false;

    const release = () => {
      // Zero artificial delay while actively moving/turning; gentle 3ms thermal yield during idle accumulation on iOS
      if (isIOS && !isMoving && state.sampleCount > 4) setTimeout(() => { gpuBusy = false; }, 3);
      else gpuBusy = false;
    };
    device.queue.onSubmittedWorkDone().then(release, release);
  }

  let lastTime = performance.now();
  function loop(now) {
    requestAnimationFrame(loop);

    if (document.hidden) {
      lastTime = now;
      return;
    }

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

    const moveRes = wasm.step_player(dt, fwd, right, up, sprint, jump);
    if (moveRes === 2) {
      resetAccum();
      showToast('NON-EUCLIDEAN THRESHOLD');
    } else if (moveRes === 1) {
      markCameraMotion();
    }

    if (!gpuBusy && state.pendingLevel !== null) {
      applyPendingLevel();
    }

    const needTrace = state.sampleCount < state.maxSpp || (state.inMotionMode && (now - state.lastMoveAt) >= 220);
    if (!gpuBusy && (needTrace || state.needsDisplayRefresh)) {
      renderFrame(needTrace);
    }

    if (targetSpp > 0 && state.sampleCount >= targetSpp) {
      window.__CYCLES_READY__ = true;
    }

    if (now - lastHudUpdate > 180) {
      lastHudUpdate = now;
      const tag = state.sampleCount >= state.maxSpp ? ' (IDLE)' : (state.inMotionMode ? ' (2x)' : '');
      $('hud-stats').textContent = `SPP: ${state.sampleCount}/${state.maxSpp}${tag} | FPS: ${Math.round(state.fpsSmooth)} | ${state.activeWidth}x${state.activeHeight} | BOUNCES: ${state.inMotionMode ? Math.min(state.maxBounces, 3) : state.maxBounces} | DENOISE: ${state.denoise ? 'ON' : 'OFF'}`;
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
