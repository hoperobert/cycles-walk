//! CYCLES WALK — Real-Time Rust + wgpu Architectural Path-Tracing Walkthrough
//!
//! 1:1 Blender 5.3.1 Cycles features showcased interactively while walking through
//! a furniture-free minimalist brutalist concrete atrium & Tadao Ando courtyard gallery.
//!
//! CLI headless render mode (for high-res verification & batch renders):
//!   cycles_walk --screenshot <bookmark_0..3> <width> <height> <samples> <out.png> [--monoliths]

mod bvh;
mod camera;
mod hud;
mod ocio;
mod renderer;
mod scene;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use bvh::Bvh;
use camera::{PlayerCamera, BOOKMARKS};
use renderer::{CyclesSettings, Renderer, LOOK_NAMES, VIEW_NAMES};
use scene::{build_architectural_scene, SceneData};

fn resolve_assets_dir() -> PathBuf {
    let candidates = [
        PathBuf::from("assets"),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("assets")))
            .unwrap_or_default(),
        PathBuf::from(r"C:\Users\robho\cycles_walk\assets"),
    ];
    for c in candidates {
        if c.join("luts/AgX_Base_sRGB.cube").exists() {
            return c;
        }
    }
    PathBuf::from("assets")
}

struct App {
    scene: SceneData,
    bvh: Bvh,
    assets_dir: PathBuf,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    cam: PlayerCamera,
    settings: CyclesSettings,
    keys: HashSet<KeyCode>,
    cursor_grabbed: bool,
    last_frame: Instant,
    fps_smooth: f32,
    hud_dirty: bool,
    status_flash: Option<(String, Instant)>,
}

impl App {
    fn new(scene: SceneData, bvh: Bvh, assets_dir: PathBuf) -> Self {
        Self {
            scene,
            bvh,
            assets_dir,
            window: None,
            renderer: None,
            cam: PlayerCamera::from_bookmark(0),
            settings: CyclesSettings::default(),
            keys: HashSet::new(),
            cursor_grabbed: false,
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            hud_dirty: true,
            status_flash: None,
        }
    }

    fn set_cursor_grab(&mut self, grab: bool) {
        if let Some(ref win) = self.window {
            let mode = if grab {
                CursorGrabMode::Locked
            } else {
                CursorGrabMode::None
            };
            let ok = win.set_cursor_grab(mode).is_ok()
                || (grab && win.set_cursor_grab(CursorGrabMode::Confined).is_ok());
            if ok || !grab {
                win.set_cursor_visible(!grab);
                self.cursor_grabbed = grab;
                self.hud_dirty = true;
            }
        }
    }

    fn flash(&mut self, msg: impl Into<String>) {
        self.status_flash = Some((msg.into(), Instant::now()));
        self.hud_dirty = true;
    }

    fn handle_hotkey(&mut self, code: KeyCode) {
        let mut reset_accum = false;

        match code {
            // Camera Bookmarks (F1..F4)
            KeyCode::F1 => { self.cam.apply_bookmark(0); self.flash(format!("VIEW: {}", BOOKMARKS[0].name)); reset_accum = true; }
            KeyCode::F2 => { self.cam.apply_bookmark(1); self.flash(format!("VIEW: {}", BOOKMARKS[1].name)); reset_accum = true; }
            KeyCode::F3 => { self.cam.apply_bookmark(2); self.flash(format!("VIEW: {}", BOOKMARKS[2].name)); reset_accum = true; }
            KeyCode::F4 => { self.cam.apply_bookmark(3); self.flash(format!("VIEW: {}", BOOKMARKS[3].name)); reset_accum = true; }

            // Toggle Cycles Light Groups (1: Sky/Sun, 2: Ceiling LEDs, 3: Warm Cove Bar, 4: Gallery Spots/Points)
            KeyCode::Digit1 => { self.settings.light_mask ^= 1; reset_accum = true; }
            KeyCode::Digit2 => { self.settings.light_mask ^= 2; reset_accum = true; }
            KeyCode::Digit3 => { self.settings.light_mask ^= 4; reset_accum = true; }
            KeyCode::Digit4 => { self.settings.light_mask ^= 8; reset_accum = true; }

            // Blender 5.3.1 Color Management (T: View Transform, L: AgX Look, +/-: Exposure)
            KeyCode::KeyT => {
                self.settings.view_transform = (self.settings.view_transform + 1) % VIEW_NAMES.len() as u32;
                self.flash(format!("VIEW TRANSFORM: {}", VIEW_NAMES[self.settings.view_transform as usize]));
            }
            KeyCode::KeyL => {
                self.settings.agx_look = (self.settings.agx_look + 1) % LOOK_NAMES.len() as u32;
                self.flash(format!("AGX LOOK: {}", LOOK_NAMES[self.settings.agx_look as usize]));
            }
            KeyCode::Equal => { self.settings.exposure = (self.settings.exposure + 0.20).min(4.0); }
            KeyCode::Minus => { self.settings.exposure = (self.settings.exposure - 0.20).max(-4.0); }

            // Sun Angle Live Adjustment (Arrow keys: Left/Right = Azimuth, Up/Down = Elevation)
            KeyCode::ArrowLeft  => { self.settings.sun_azimuth_deg = (self.settings.sun_azimuth_deg - 10.0).rem_euclid(360.0); reset_accum = true; }
            KeyCode::ArrowRight => { self.settings.sun_azimuth_deg = (self.settings.sun_azimuth_deg + 10.0).rem_euclid(360.0); reset_accum = true; }
            KeyCode::ArrowUp    => { self.settings.sun_elevation_deg = (self.settings.sun_elevation_deg + 5.0).clamp(6.0, 86.0); reset_accum = true; }
            KeyCode::ArrowDown  => { self.settings.sun_elevation_deg = (self.settings.sun_elevation_deg - 5.0).clamp(6.0, 86.0); reset_accum = true; }

            // Cycles Integrator Controls
            KeyCode::KeyN => {
                self.settings.denoise_enabled = !self.settings.denoise_enabled;
                self.flash(format!("DENOISER: {}", if self.settings.denoise_enabled { "ON" } else { "OFF" }));
            }
            KeyCode::BracketRight => {
                self.settings.max_bounces = (self.settings.max_bounces + 2).min(24);
                reset_accum = true;
            }
            KeyCode::BracketLeft => {
                self.settings.max_bounces = self.settings.max_bounces.saturating_sub(2).max(2);
                reset_accum = true;
            }

            // Physical Camera Lens & Depth of Field
            KeyCode::KeyZ => {
                self.cam.focal_mm = match self.cam.focal_mm as i32 {
                    ..=24 => 28.0,
                    25..=28 => 35.0,
                    29..=35 => 50.0,
                    36..=50 => 85.0,
                    _ => 24.0,
                };
                self.flash(format!("LENS: {}MM", self.cam.focal_mm as i32));
                reset_accum = true;
            }
            KeyCode::KeyB => {
                self.cam.fstop = if self.cam.fstop <= 0.01 {
                    2.8
                } else if self.cam.fstop < 4.0 {
                    1.4
                } else {
                    0.0
                };
                reset_accum = true;
            }
            KeyCode::KeyG => {
                self.settings.bloom_strength = if self.settings.bloom_strength > 0.01 { 0.0 } else { 0.055 };
            }

            // Toggle Ground-Floor Optical Monoliths (V), Fly Mode (F), Crouch (C), HUD (H)
            KeyCode::KeyV => {
                self.settings.show_monoliths = !self.settings.show_monoliths;
                self.flash(if self.settings.show_monoliths {
                    "OPTICAL MONOLITHS: ON"
                } else {
                    "PURE ARCHITECTURE MODE"
                });
                reset_accum = true;
            }
            KeyCode::KeyF => {
                self.cam.fly_mode = !self.cam.fly_mode;
                self.flash(if self.cam.fly_mode { "FLY MODE" } else { "WALK MODE" });
            }
            KeyCode::KeyC => {
                self.cam.crouch = !self.cam.crouch;
                reset_accum = true;
            }
            KeyCode::KeyH => {
                self.settings.hud_enabled = !self.settings.hud_enabled;
            }
            KeyCode::KeyR => {
                self.cam.apply_bookmark(0);
                self.settings = CyclesSettings::default();
                self.flash("RESET TO DEFAULTS");
                reset_accum = true;
            }
            KeyCode::F12 => {
                if let Some(ref mut ren) = self.renderer {
                    let fname = format!("cycles_render_{}.png", std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0));
                    let out = PathBuf::from(&fname);
                    println!("Rendering 128-sample Cycles PNG to {}...", out.display());
                    match ren.render_to_png(&self.cam, &self.settings, 128, &out) {
                        Ok(()) => {
                            println!("Saved {}", out.display());
                            self.flash(format!("SAVED {}", fname));
                        }
                        Err(e) => eprintln!("Render failed: {e}"),
                    }
                    reset_accum = true;
                }
            }
            KeyCode::Escape => {
                self.set_cursor_grab(false);
            }
            _ => return,
        }

        self.hud_dirty = true;
        if reset_accum {
            if let Some(ref mut ren) = self.renderer {
                ren.reset_accumulation();
            }
        }
    }

    fn build_hud_lines(&self, sample_count: u32) -> Vec<String> {
        let vt = VIEW_NAMES[self.settings.view_transform as usize];
        let lk = if self.settings.view_transform == 0 {
            format!(" - {}", LOOK_NAMES[self.settings.agx_look as usize])
        } else {
            String::new()
        };
        let dof = if self.cam.fstop > 0.05 {
            format!("F/{:.1}", self.cam.fstop)
        } else {
            "OFF".to_string()
        };
        let m = self.settings.light_mask;
        let onoff = |bit: u32| if (m & bit) != 0 { "ON" } else { "OFF" };

        let mut lines = vec![
            format!("CYCLES WALK  |  BLENDER 5.3.1 1:1 RUST GPU PATH TRACER"),
            format!(
                "SPP: {:>4}  |  FPS: {:>2}  |  BOUNCES: {:>2}  |  DENOISE[N]: {}",
                sample_count,
                self.fps_smooth.round() as u32,
                self.settings.max_bounces,
                if self.settings.denoise_enabled { "ON" } else { "OFF" }
            ),
            format!(
                "VIEW[T/L]: {}{}  |  EXP[+/-]: {:+.1} EV",
                vt, lk, self.settings.exposure
            ),
            format!(
                "SUN[ARROWS]: {:.0}E/{:.0}A  |  LENS[Z]: {}MM  |  DOF[B]: {}",
                self.settings.sun_elevation_deg,
                self.settings.sun_azimuth_deg,
                self.cam.focal_mm as i32,
                dof
            ),
            format!(
                "LIGHTS: [1]SKY:{} [2]LEDS:{} [3]COVE:{} [4]SPOTS:{}",
                onoff(1), onoff(2), onoff(4), onoff(8)
            ),
            format!(
                "WALK: WASD+MOUSE  [SHIFT]SPRINT [F]FLY [V]BSDF SPHERES:{} [F1-F4]VIEWS [H]HUD [F12]PNG",
                if self.settings.show_monoliths { "ON" } else { "OFF" }
            ),
        ];

        if !self.cursor_grabbed {
            lines.push("CLICK WINDOW TO LOOK AROUND  |  ESC TO RELEASE CURSOR".to_string());
        } else if let Some((ref msg, t)) = self.status_flash {
            if t.elapsed().as_secs_f32() < 3.0 {
                lines.push(format!(">> {}", msg));
            }
        }
        lines
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Cycles Walk — Blender 5.3.1 1:1 Rust GPU Path Tracer")
            .with_inner_size(PhysicalSize::new(1280, 800));
        let win = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let sz = win.inner_size();
        let ren = Renderer::new(
            Some(win.clone()),
            sz.width,
            sz.height,
            &self.scene,
            &self.bvh,
            &self.assets_dir,
        )
        .expect("init wgpu renderer");
        self.window = Some(win);
        self.renderer = Some(ren);
        self.last_frame = Instant::now();
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.cursor_grabbed {
                let sens = 0.0022f32;
                self.cam.yaw += dx as f32 * sens;
                self.cam.pitch = (self.cam.pitch - dy as f32 * sens).clamp(-1.45, 1.45);
                if let Some(ref mut ren) = self.renderer {
                    ren.reset_accumulation();
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) => {
                if let Some(ref mut ren) = self.renderer {
                    ren.resize(sz.width, sz.height);
                    self.hud_dirty = true;
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                if !self.cursor_grabbed {
                    self.set_cursor_grab(true);
                }
            }
            WindowEvent::KeyboardInput { event: ke, .. } => {
                if let PhysicalKey::Code(code) = ke.physical_key {
                    match ke.state {
                        ElementState::Pressed => {
                            let is_new = self.keys.insert(code);
                            if is_new || matches!(code, KeyCode::ArrowLeft | KeyCode::ArrowRight | KeyCode::ArrowUp | KeyCode::ArrowDown | KeyCode::Equal | KeyCode::Minus) {
                                self.handle_hotkey(code);
                            }
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.001, 0.05);
                self.last_frame = now;
                self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

                let fwd = (self.keys.contains(&KeyCode::KeyW) as i32 - self.keys.contains(&KeyCode::KeyS) as i32) as f32;
                let right = (self.keys.contains(&KeyCode::KeyD) as i32 - self.keys.contains(&KeyCode::KeyA) as i32) as f32;
                let up = (self.keys.contains(&KeyCode::KeyE) as i32 - self.keys.contains(&KeyCode::KeyQ) as i32) as f32;
                let sprint = self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);
                let jump = self.keys.contains(&KeyCode::Space);

                let moved = self.cam.update(dt, fwd, right, up, sprint, jump, &self.scene.colliders);
                if moved {
                    if let Some(ref mut ren) = self.renderer {
                        ren.reset_accumulation();
                    }
                }

                // Refresh HUD periodically (every 8 frames or on state change)
                let cur_spp = self.renderer.as_ref().map(|r| r.sample_count).unwrap_or(0);
                let cur_fi = self.renderer.as_ref().map(|r| r.frame_index).unwrap_or(0);
                if self.settings.hud_enabled && (self.hud_dirty || cur_fi % 8 == 0) {
                    let lines = self.build_hud_lines(cur_spp);
                    if let Some(ref mut ren) = self.renderer {
                        ren.hud.render_lines(&lines, self.cursor_grabbed);
                        ren.upload_hud();
                    }
                    self.hud_dirty = false;
                }

                if let Some(ref mut ren) = self.renderer {
                    match ren.render_to_surface(&self.cam, &self.settings) {
                        Ok(()) => {}
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            if let Some(ref win) = self.window {
                                let sz = win.inner_size();
                                ren.resize(sz.width, sz.height);
                            }
                        }
                        Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
                        Err(_) => {}
                    }
                }

                if let Some(ref win) = self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let assets_dir = resolve_assets_dir();

    println!("Building minimalist concrete architecture & SAH BVH...");
    let t0 = Instant::now();
    let scene = build_architectural_scene();
    let tri_count = scene.triangles.len();
    let bvh = Bvh::build(scene.triangles.clone());
    println!(
        "Built SAH BVH: {} triangles -> {} BVH nodes in {:.1}ms",
        tri_count,
        bvh.nodes.len(),
        t0.elapsed().as_secs_f32() * 1000.0
    );

    // Headless GPU screenshot mode:
    //   cycles_walk --screenshot <view_idx 0..3> <w> <h> <samples> <out.png> [--monoliths] [--view-transform N]
    if args.len() >= 7 && args[1] == "--screenshot" {
        let view_idx: usize = args[2].parse().unwrap_or(0);
        let w: u32 = args[3].parse().unwrap_or(1024);
        let h: u32 = args[4].parse().unwrap_or(1024);
        let samples: u32 = args[5].parse().unwrap_or(128);
        let out_path = Path::new(&args[6]);

        let mut settings = CyclesSettings::default();
        if args.iter().any(|a| a == "--monoliths") {
            settings.show_monoliths = true;
        }
        if let Some(pos) = args.iter().position(|a| a == "--view-transform") {
            if let Some(v) = args.get(pos + 1).and_then(|s| s.parse::<u32>().ok()) {
                settings.view_transform = v;
            }
        }
        let cam = PlayerCamera::from_bookmark(view_idx);
        let mut ren = Renderer::new(None, w, h, &scene, &bvh, &assets_dir)
            .expect("Failed creating headless GPU renderer");

        let tr = Instant::now();
        ren.render_to_png(&cam, &settings, samples, out_path)
            .expect("Failed rendering screenshot");
        println!(
            "Rendered {}x{} ({} spp) to {} in {:.2}s on {}",
            w,
            h,
            samples,
            out_path.display(),
            tr.elapsed().as_secs_f32(),
            ren.adapter_name
        );
        return;
    }

    // Interactive real-time walkthrough window
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(scene, bvh, assets_dir);
    event_loop.run_app(&mut app).expect("run event loop");
}
