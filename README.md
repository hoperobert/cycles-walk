# CYCLES WALK — 1:1 Blender 5.3.1 Cycles Real-Time Path-Traced Walkthrough

A real-time Rust + WebGPU/WGSL architectural & liminal-space walkthrough game implementing **Blender 5.3.1 Cycles** rendering algorithms 1:1 — running smoothly on both desktop GPUs and mobile (iOS Safari/Chrome & Android WebGPU).

---

## 1:1 Blender 5.3.1 Cycles Feature Parity

| Blender 5.3.1 Subsystem | Implementation |
|---|---|
| **Principled BSDF v2** (`node_principled_bsdf.oso`) | GGX microfacet + Heitz VNDF importance sampling, exact dielectric Fresnel (`node_fresnel.h`), `Specular IOR Level`, F82-Tint conductor metallic Fresnel, dielectric Clearcoat, refractive Transmission + TIR, **Cauchy Spectral Dispersion** (Fraunhofer F/d/C lines + Golden-Ratio QMC), **Airy Thin-Film Interference** (nm thickness + film IOR) |
| **Sampling & Integrator** | Progressive Monte Carlo path tracing, Cranley-Patterson **R2 Quasi-Monte Carlo** low-discrepancy sampler, **Adaptive Sampling (`Noise Threshold`)** using zero-VRAM running variance in `accum_buf.a`, **`Filter Glossy`** indirect roughness clamping, **Transparent Shadows** with early-exit BVH shadow traversal, unbiased Russian Roulette, indirect firefly clamping |
| **Light Sources & MIS** | Power-heuristic Multiple Importance Sampling for **Sun** (physical angular diameter), **Rectangle Area** (`Spread` beam angle), **Point** (spherical soft radius), and **Spot** (`Spot Size` + `Spot Blend` penumbra) with blackbody Kelvin photometry |
| **World & Sky** | **Nishita Physical Sky** (`node_sky_texture.oso`) — Rayleigh + Mie scattering + limb-darkened solar disk |
| **Camera** | Physical 36mm full-frame focal length (`mm`) + thin-lens bokeh **Depth of Field** (`f-stop` & focus distance) |
| **Denoising** | 3-pass edge-preserving À-Trous Wavelet Denoiser guided by Cycles `RGB_ALBEDO_NORMAL` AOVs + 3×3 variance outlier suppression |
| **Color Management (OCIO 1:1)** | Exact Blender 5.3.1 `config.ocio` LUTs parsed in Rust WASM (`AgX_Base_sRGB.cube`, `pbrNeutral.cube`, `AgX_False_Color.spi1d`) with exact `Linear Rec.709 → FilmLight E-Gamut` matrix, all 5 **AgX Looks** (`Base`, `Punchy`, `Medium High`, `High`, `Low`), Filmic, Standard, and Compositor **Glare (Fog Glow)** bloom |
| **Viewport Performance & Mobile** | Blender-style **`2× Motion Scale`** (interactive half-res + bilinear upscale during walking/turning → instant full-res progressive refinement when still), `onSubmittedWorkDone()` GPU backpressure, lazy `pbrNeutral.cube` loading, `Fast / Balanced / High` presets, touch-device `backdrop-filter` bypass, and bounce-aware procedural LOD |
| **Accelerator** | Pure-Rust 12-bin **Surface Area Heuristic (SAH) BVH** compiled to `wasm32-unknown-unknown` (~5–15ms live world hot-swap) |

---

## 5 Playable Liminal & Impossible-Space Worlds

Switch worlds live with zero reload (`[` / `]` on desktop, or bottom-right pills on mobile):

1. **Brutalist Atrium & Tadao Ando Courtyard** — Double-height board-formed concrete atrium, walkable 20-step concrete staircase, mezzanine bridge, skylight shaft, Tadao Ando tie-rod courtyard gallery, and optical BSDF study.
2. **Backrooms Level 0 ∞** — Damp patterned yellow wallpaper with wood baseboards, damp office carpet, white acoustic drop-ceiling grid, humming 4300K fluorescent troffers, and seamless **2D infinite non-Euclidean maze wrapping**.
3. **Dreamcore Poolrooms ∞** — Glossy 22cm white ceramic tiles, rippling physical `IOR 1.333` turquoise water over glowing mosaic pool floors, semicircular arches, staircase-to-nowhere into a sealed ceiling, and an **infinite arched water tunnel**.
4. **Surreal Palazzo ∞** — Sun-baked Mediterranean terracotta arcades, golden-hour De Chirico shadows across glossy veined black-and-white checkered marble, upside-down Escher stairs, and a freestanding limestone archway that warps into a **"bigger-on-the-inside" cobalt & checkered-marble colonnade**.
5. **Gothic Crypt & Moonlit Cloister ∞** — Medieval dark-fantasy liminal abbey with weathered mossy ashlar masonry, puddle-wet dark slate flagstones, pointed Gothic lancet arches, roaring forged-iron fire brazier & 1950K wall torches under cold twilight moonlight, and an **endless torchlit crypt corridor**.

---

## Running Locally

### WebGPU + Rust WASM (Desktop & Mobile)
Serve the project root over HTTP/HTTPS (WebGPU requires `localhost` or HTTPS):
```powershell
.\serve.ps1 -Port 8765 -Root .
```
Open `http://127.0.0.1:8765/web/` in Chrome, Edge, or Safari/iOS Chrome (via HTTPS/Tailscale Serve for mobile).

### Rebuilding the Rust WASM Core
```powershell
cd wasm_core
cargo build --release --target wasm32-unknown-unknown
Copy-Item target\wasm32-unknown-unknown\release\cycles_walk_core.wasm ..\web\cycles_walk_core.wasm -Force
```

### Native Desktop `wgpu` Build
The native Rust `wgpu`/`winit` desktop host is included in `src/` and `Cargo.toml`:
```bash
cargo run --release
```

---

## Controls

| Action | Desktop | Mobile (iOS / Android) |
|---|---|---|
| Walk / Sprint | `WASD` + `Shift` | Left virtual thumb joystick (outer ring = sprint) |
| Look Around | Click viewport + Mouse | Drag anywhere on right side of screen |
| Switch Worlds | `[` / `]` | Bottom-right world pills (`Atrium`, `Backrooms`, `Pools`, `Palazzo`, `Gothic`) |
| Cycle Viewpoints | `F1` – `F4` | `View ↻` pill |
| Cycles Properties | `Tab` | `Cycles` pill |
| Hide UI / Save PNG | `H` / `F12` | `Hide` pill / Cycles panel |
