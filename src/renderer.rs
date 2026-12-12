//! wgpu GPU Path Tracing Renderer:
//!   Pass 1: Progressive Monte Carlo Path Tracer (`shaders/pathtrace.wgsl`)
//!   Pass 2: 3-iteration Edge-Preserving À-Trous Denoiser (`shaders/denoise.wgsl`)
//!   Pass 3: 1:1 Blender 5.3.1 OCIO Display Transform + Fog Glow Bloom + HUD (`shaders/display.wgsl`)
//! Supports both real-time interactive windowed mode AND headless `--screenshot` GPU rendering!

use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::bvh::Bvh;
use crate::camera::PlayerCamera;
use crate::hud::HudOverlay;
use crate::ocio::{f32_slice_to_f16_bytes, load_cube_lut, load_spi1d_lut};
use crate::scene::{blackbody_rgb, SceneData};

pub const VIEW_NAMES: [&str; 5] = [
    "AgX (Blender 5.3)",
    "Khronos PBR Neutral",
    "Filmic",
    "Standard",
    "AgX False Color",
];

pub const LOOK_NAMES: [&str; 5] = [
    "Base Contrast",
    "Punchy",
    "Medium High Contrast",
    "High Contrast",
    "Low Contrast",
];

#[derive(Clone, Debug)]
pub struct CyclesSettings {
    pub view_transform: u32,
    pub agx_look: u32,
    pub exposure: f32,
    pub gamma: f32,
    pub bloom_strength: f32,
    pub max_bounces: u32,
    pub samples_per_frame: u32,
    pub denoise_enabled: bool,
    pub hud_enabled: bool,
    pub show_monoliths: bool,
    pub light_mask: u32, // bit 0=Sky/Sun, 1=Ceiling LEDs, 2=Warm Cove Bar, 3=Gallery Spots/Points
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    pub sun_angle_deg: f32, // Cycles Sun Angular Diameter (degrees)
    pub sun_strength: f32,
    pub sky_strength: f32,
}

impl Default for CyclesSettings {
    fn default() -> Self {
        Self {
            view_transform: 0, // AgX
            agx_look: 1,       // AgX - Punchy (matches the crisp brutalist contrast of Ref 1 & 2!)
            exposure: 0.15,
            gamma: 1.0,
            bloom_strength: 0.055,
            max_bounces: 8,
            samples_per_frame: 1,
            denoise_enabled: true,
            hud_enabled: true,
            show_monoliths: false, // Pure furniture-free architecture by default; press [V] to toggle!
            light_mask: 0b0111,    // Sky/Sun + Ceiling LEDs + Warm Cove Bar ON; Spots toggleable with [4]
            sun_elevation_deg: 58.0, // High grazing angle pouring down right Atrium skylight & into Courtyard!
            sun_azimuth_deg: 215.0,  // Angled from West-South-West so it floods BOTH skylight shaft & courtyard!
            sun_angle_deg: 4.5,      // Soft crisp architectural daylight penumbra
            sun_strength: 7.5,
            sky_strength: 1.35,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PathTraceUniforms {
    cam_pos: [f32; 3],
    frame_index: u32,
    cam_fwd: [f32; 3],
    sample_count: u32,
    cam_right: [f32; 3],
    width: u32,
    cam_up: [f32; 3],
    height: u32,

    sensor_half_w: f32,
    sensor_half_h: f32,
    aperture_radius: f32,
    focus_dist: f32,

    sun_dir: [f32; 3],
    sun_cos_half_angle: f32,
    sun_color: [f32; 3],
    sun_strength: f32,

    sky_strength: f32,
    max_bounces: u32,
    samples_per_frame: u32,
    light_mask: u32,

    show_monoliths: u32,
    num_lights: u32,
    num_spheres: u32,
    clamp_indirect: f32,
    adaptive_threshold: f32,
    filter_glossy: f32,
    pad_u0: f32,
    pad_u1: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct DenoiseUniforms {
    width: u32,
    height: u32,
    step_size: u32,
    sample_count: u32,
    enabled: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct DisplayUniforms {
    width: u32,
    height: u32,
    view_transform: u32,
    agx_look: u32,
    exposure: f32,
    gamma: f32,
    bloom_strength: f32,
    hud_enabled: u32,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: Option<wgpu::Surface<'static>>,
    pub surface_config: Option<wgpu::SurfaceConfiguration>,
    pub target_format: wgpu::TextureFormat,
    pub adapter_name: String,

    pub width: u32,
    pub height: u32,
    pub frame_index: u32,
    pub sample_count: u32,

    // Scene buffers
    bvh_buf: wgpu::Buffer,
    tri_buf: wgpu::Buffer,
    mat_buf: wgpu::Buffer,
    light_buf: wgpu::Buffer,
    sphere_buf: wgpu::Buffer,
    num_lights: u32,
    num_spheres: u32,

    // Per-resolution accumulation & AOV buffers
    accum_buf: wgpu::Buffer,
    albedo_buf: wgpu::Buffer,
    normal_buf: wgpu::Buffer,
    denoise_a_buf: wgpu::Buffer,
    denoise_b_buf: wgpu::Buffer,

    // Uniform buffers
    pt_uniform_buf: wgpu::Buffer,
    dn_uniform_bufs: [wgpu::Buffer; 3],
    disp_uniform_buf: wgpu::Buffer,

    // Blender 5.3.1 OCIO LUT GPU textures
    lut_agx_view: wgpu::TextureView,
    lut_pbr_view: wgpu::TextureView,
    lut_fc_view: wgpu::TextureView,
    lut_sampler: wgpu::Sampler,

    // Minimalist HUD texture
    hud_tex: wgpu::Texture,
    hud_view: wgpu::TextureView,
    hud_sampler: wgpu::Sampler,
    pub hud: HudOverlay,

    // Pipelines & Bind Groups
    pt_bgl: wgpu::BindGroupLayout,
    pt_pipeline: wgpu::ComputePipeline,
    pt_bg: wgpu::BindGroup,

    dn_bgl: wgpu::BindGroupLayout,
    dn_pipeline: wgpu::ComputePipeline,
    dn_bgs: [wgpu::BindGroup; 3],

    disp_bgl: wgpu::BindGroupLayout,
    disp_pipeline: wgpu::RenderPipeline,
    disp_bg: wgpu::BindGroup,
}

impl Renderer {
    pub fn new(
        window: Option<Arc<Window>>,
        width: u32,
        height: u32,
        scene: &SceneData,
        bvh: &Bvh,
        assets_dir: &Path,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..Default::default()
        });

        let surface = match &window {
            Some(win) => Some(
                instance
                    .create_surface(win.clone())
                    .map_err(|e| format!("Failed creating surface: {e}"))?,
            ),
            None => None,
        };

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface.as_ref(),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "No suitable Vulkan/DX12 GPU adapter found".to_string())?;

        let adapter_name = adapter.get_info().name.clone();
        println!("GPU Adapter: {} ({:?})", adapter_name, adapter.get_info().backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("CyclesWalkDevice"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Failed requesting GPU device: {e}"))?;

        let (surface_config, target_format) = if let Some(ref surf) = surface {
            let caps = surf.get_capabilities(&adapter);
            // Pick a NON-sRGB format because our exact Blender OCIO AgX shader outputs sRGB directly!
            let fmt = caps
                .formats
                .iter()
                .copied()
                .find(|f| !f.is_srgb())
                .unwrap_or(caps.formats[0]);
            let cfg = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                format: fmt,
                width: width.max(1),
                height: height.max(1),
                present_mode: wgpu::PresentMode::AutoVsync,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surf.configure(&device, &cfg);
            (Some(cfg), fmt)
        } else {
            (None, wgpu::TextureFormat::Rgba8Unorm)
        };

        // --- Load exact Blender 5.3.1 OCIO LUTs ---
        let agx_lut = load_cube_lut(assets_dir.join("luts/AgX_Base_sRGB.cube"))?;
        let pbr_lut = load_cube_lut(assets_dir.join("luts/pbrNeutral.cube"))?;
        let fc_lut = load_spi1d_lut(assets_dir.join("luts/AgX_False_Color.spi1d"))?;

        let lut_agx_view = Self::upload_lut_3d(&device, &queue, "AgX_Base_sRGB", agx_lut.size, &agx_lut.data);
        let lut_pbr_view = Self::upload_lut_3d(&device, &queue, "pbrNeutral", pbr_lut.size, &pbr_lut.data);
        let lut_fc_view = Self::upload_lut_1d(&device, &queue, "AgX_False_Color", fc_lut.length, &fc_lut.data);

        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("LutSampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let hud_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("HudSampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // --- Upload Scene Geometry, SAH BVH, Materials, Lights, Spheres ---
        let bvh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BvhNodes"),
            contents: bytemuck::cast_slice(&bvh.nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tri_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Triangles"),
            contents: bytemuck::cast_slice(&bvh.triangles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Materials"),
            contents: bytemuck::cast_slice(&scene.materials),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lights"),
            contents: bytemuck::cast_slice(&scene.lights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let sphere_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Spheres"),
            contents: bytemuck::cast_slice(&scene.spheres),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let pt_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("PtUniforms"),
            size: std::mem::size_of::<PathTraceUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dn_uniform_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("DnUniforms_{i}")),
                size: std::mem::size_of::<DenoiseUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let disp_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DispUniforms"),
            size: std::mem::size_of::<DisplayUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Compile WGSL Shaders ---
        let pt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PathTraceShader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/pathtrace.wgsl").into()),
        });
        let dn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DenoiseShader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/denoise.wgsl").into()),
        });
        let disp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DisplayShader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/display.wgsl").into()),
        });

        // --- Bind Group Layouts ---
        let pt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("PtBGL"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage(1, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(5, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(6, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(7, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage(8, wgpu::ShaderStages::COMPUTE, false),
            ],
        });

        let dn_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DnBGL"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage(1, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(2, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(3, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage(4, wgpu::ShaderStages::COMPUTE, false),
            ],
        });

        let disp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DispBGL"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::FRAGMENT),
                bgl_storage(1, wgpu::ShaderStages::FRAGMENT, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // --- Pipelines ---
        let pt_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("PtPipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("PtLayout"),
                bind_group_layouts: &[&pt_bgl],
                push_constant_ranges: &[],
            })),
            module: &pt_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let dn_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("DnPipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("DnLayout"),
                bind_group_layouts: &[&dn_bgl],
                push_constant_ranges: &[],
            })),
            module: &dn_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let disp_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("DispPipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("DispLayout"),
                bind_group_layouts: &[&disp_bgl],
                push_constant_ranges: &[],
            })),
            vertex: wgpu::VertexState {
                module: &disp_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &disp_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (accum_buf, albedo_buf, normal_buf, denoise_a_buf, denoise_b_buf, hud_tex, hud_view) =
            Self::create_sized_resources(&device, width.max(1), height.max(1));

        let pt_bg = Self::make_pt_bg(
            &device,
            &pt_bgl,
            &pt_uniform_buf,
            &bvh_buf,
            &tri_buf,
            &mat_buf,
            &light_buf,
            &sphere_buf,
            &accum_buf,
            &albedo_buf,
            &normal_buf,
        );

        let dn_bgs = Self::make_dn_bgs(
            &device,
            &dn_bgl,
            &dn_uniform_bufs,
            &accum_buf,
            &albedo_buf,
            &normal_buf,
            &denoise_a_buf,
            &denoise_b_buf,
        );

        let disp_bg = Self::make_disp_bg(
            &device,
            &disp_bgl,
            &disp_uniform_buf,
            &denoise_a_buf,
            &lut_agx_view,
            &lut_pbr_view,
            &lut_fc_view,
            &lut_sampler,
            &hud_view,
            &hud_sampler,
        );

        Ok(Self {
            device,
            queue,
            surface,
            surface_config,
            target_format,
            adapter_name,
            width: width.max(1),
            height: height.max(1),
            frame_index: 0,
            sample_count: 0,
            bvh_buf,
            tri_buf,
            mat_buf,
            light_buf,
            sphere_buf,
            num_lights: scene.lights.len() as u32,
            num_spheres: scene.spheres.len() as u32,
            accum_buf,
            albedo_buf,
            normal_buf,
            denoise_a_buf,
            denoise_b_buf,
            pt_uniform_buf,
            dn_uniform_bufs,
            disp_uniform_buf,
            lut_agx_view,
            lut_pbr_view,
            lut_fc_view,
            lut_sampler,
            hud_tex,
            hud_view,
            hud_sampler,
            hud: HudOverlay::new(width.max(1), height.max(1)),
            pt_bgl,
            pt_pipeline,
            pt_bg,
            dn_bgl,
            dn_pipeline,
            dn_bgs,
            disp_bgl,
            disp_pipeline,
            disp_bg,
        })
    }

    pub fn reset_accumulation(&mut self) {
        self.sample_count = 0;
    }

    pub fn resize(&mut self, new_w: u32, new_h: u32) {
        let w = new_w.max(1);
        let h = new_h.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        self.sample_count = 0;

        if let (Some(surf), Some(cfg)) = (&self.surface, &mut self.surface_config) {
            cfg.width = w;
            cfg.height = h;
            surf.configure(&self.device, cfg);
        }

        let (accum_buf, albedo_buf, normal_buf, denoise_a_buf, denoise_b_buf, hud_tex, hud_view) =
            Self::create_sized_resources(&self.device, w, h);
        self.accum_buf = accum_buf;
        self.albedo_buf = albedo_buf;
        self.normal_buf = normal_buf;
        self.denoise_a_buf = denoise_a_buf;
        self.denoise_b_buf = denoise_b_buf;
        self.hud_tex = hud_tex;
        self.hud_view = hud_view;
        self.hud.resize(w, h);

        self.pt_bg = Self::make_pt_bg(
            &self.device,
            &self.pt_bgl,
            &self.pt_uniform_buf,
            &self.bvh_buf,
            &self.tri_buf,
            &self.mat_buf,
            &self.light_buf,
            &self.sphere_buf,
            &self.accum_buf,
            &self.albedo_buf,
            &self.normal_buf,
        );
        self.dn_bgs = Self::make_dn_bgs(
            &self.device,
            &self.dn_bgl,
            &self.dn_uniform_bufs,
            &self.accum_buf,
            &self.albedo_buf,
            &self.normal_buf,
            &self.denoise_a_buf,
            &self.denoise_b_buf,
        );
        self.disp_bg = Self::make_disp_bg(
            &self.device,
            &self.disp_bgl,
            &self.disp_uniform_buf,
            &self.denoise_a_buf,
            &self.lut_agx_view,
            &self.lut_pbr_view,
            &self.lut_fc_view,
            &self.lut_sampler,
            &self.hud_view,
            &self.hud_sampler,
        );
    }

    pub fn upload_hud(&self) {
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.hud_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.hud.pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    fn write_uniforms(&mut self, cam: &PlayerCamera, settings: &CyclesSettings) {
        self.frame_index = self.frame_index.wrapping_add(1);
        self.sample_count = self.sample_count.saturating_add(settings.samples_per_frame);

        let (fwd, right, up) = cam.basis();
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let (half_w, half_h) = cam.sensor_half_extents(aspect);
        let aperture_radius = if cam.fstop > 0.05 {
            (cam.focal_mm * 0.001) / (2.0 * cam.fstop)
        } else {
            0.0
        };

        let el = settings.sun_elevation_deg.to_radians();
        let az = settings.sun_azimuth_deg.to_radians();
        let sun_dir = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize();
        // Warm-neutral natural sunlight color shifting warmer at low sun elevations
        let sun_kelvin = 3600.0 + (el.sin().clamp(0.0, 1.0)).powf(0.45) * 2300.0;
        let sun_color = blackbody_rgb(sun_kelvin);

        let pt_u = PathTraceUniforms {
            cam_pos: cam.position.to_array(),
            frame_index: self.frame_index,
            cam_fwd: fwd.to_array(),
            sample_count: self.sample_count,
            cam_right: right.to_array(),
            width: self.width,
            cam_up: up.to_array(),
            height: self.height,
            sensor_half_w: half_w,
            sensor_half_h: half_h,
            aperture_radius,
            focus_dist: cam.focus_dist,
            sun_dir: sun_dir.to_array(),
            sun_cos_half_angle: (settings.sun_angle_deg.to_radians() * 0.5).cos(),
            sun_color,
            sun_strength: settings.sun_strength,
            sky_strength: settings.sky_strength,
            max_bounces: settings.max_bounces,
            samples_per_frame: settings.samples_per_frame,
            light_mask: settings.light_mask,
            show_monoliths: u32::from(settings.show_monoliths),
            num_lights: self.num_lights,
            num_spheres: self.num_spheres,
            clamp_indirect: 12.0,
            adaptive_threshold: 0.015,
            filter_glossy: 0.40,
            pad_u0: 0.0,
            pad_u1: 0.0,
        };
        self.queue.write_buffer(&self.pt_uniform_buf, 0, bytemuck::bytes_of(&pt_u));

        let steps = [1u32, 2, 4];
        for (i, &step) in steps.iter().enumerate() {
            let dn_u = DenoiseUniforms {
                width: self.width,
                height: self.height,
                step_size: step,
                sample_count: self.sample_count,
                enabled: u32::from(settings.denoise_enabled),
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            self.queue.write_buffer(&self.dn_uniform_bufs[i], 0, bytemuck::bytes_of(&dn_u));
        }

        let disp_u = DisplayUniforms {
            width: self.width,
            height: self.height,
            view_transform: settings.view_transform,
            agx_look: settings.agx_look,
            exposure: settings.exposure,
            gamma: settings.gamma,
            bloom_strength: settings.bloom_strength,
            hud_enabled: u32::from(settings.hud_enabled),
        };
        self.queue.write_buffer(&self.disp_uniform_buf, 0, bytemuck::bytes_of(&disp_u));
    }

    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        run_denoise: bool,
    ) {
        let wg_x = self.width.div_ceil(8);
        let wg_y = self.height.div_ceil(8);

        // Pass 1: Cycles Progressive Path Tracer
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("PathTracePass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pt_pipeline);
            cpass.set_bind_group(0, &self.pt_bg, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 2: 3-iteration Edge-Preserving À-Trous Denoiser
        // (accum -> denoise_a [step 1] -> denoise_b [step 2] -> denoise_a [step 4])
        if run_denoise {
            for i in 0..3 {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("DenoisePass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.dn_pipeline);
                cpass.set_bind_group(0, &self.dn_bgs[i], &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        // Pass 3: Blender 5.3.1 OCIO Display Transform + Bloom + HUD
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("DisplayPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.disp_pipeline);
            rpass.set_bind_group(0, &self.disp_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
    }

    pub fn render_to_surface(&mut self, cam: &PlayerCamera, settings: &CyclesSettings) -> Result<(), wgpu::SurfaceError> {
        let surf = self.surface.as_ref().expect("No window surface");
        let frame = surf.get_current_texture()?;
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        self.write_uniforms(cam, settings);

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("FrameEncoder"),
        });
        self.encode_passes(&mut encoder, &view, true);
        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
        Ok(())
    }

    /// Render a clean multi-sample Cycles PNG (used for BOTH headless `--screenshot` & interactive `[F12]`!)
    pub fn render_to_png(
        &mut self,
        cam: &PlayerCamera,
        settings: &CyclesSettings,
        total_samples: u32,
        out_path: &Path,
    ) -> Result<(), String> {
        let mut s_cfg = settings.clone();
        s_cfg.hud_enabled = false;
        s_cfg.samples_per_frame = 4;

        let out_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("OffscreenPng"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.reset_accumulation();
        let iters = total_samples.div_ceil(s_cfg.samples_per_frame);
        for i in 0..iters {
            self.write_uniforms(cam, &s_cfg);
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("OfflineEncoder"),
            });
            let is_last = i + 1 == iters;
            if is_last {
                self.encode_passes(&mut encoder, &out_view, true);
            } else {
                let wg_x = self.width.div_ceil(8);
                let wg_y = self.height.div_ceil(8);
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("OfflinePtPass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pt_pipeline);
                cpass.set_bind_group(0, &self.pt_bg, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.queue.submit(std::iter::once(encoder.finish()));
            if (i + 1) % 8 == 0 || is_last {
                self.device.poll(wgpu::Maintain::Wait);
            }
        }

        // Read back texture to CPU and save PNG
        let bytes_per_pixel = 4u32;
        let unpadded_bpr = self.width * bytes_per_pixel;
        let padded_bpr = (unpadded_bpr + 255) & !255;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ReadbackBuf"),
            size: (padded_bpr * self.height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("CopyEncoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("Map channel err: {e}"))?
            .map_err(|e| format!("Map err: {e}"))?;

        let mapped = slice.get_mapped_range();
        let is_bgra = matches!(
            self.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let mut rgb = Vec::with_capacity((self.width * self.height * 3) as usize);
        for y in 0..self.height {
            let row_start = (y * padded_bpr) as usize;
            let row = &mapped[row_start..row_start + unpadded_bpr as usize];
            for px in row.chunks_exact(4) {
                if is_bgra {
                    rgb.push(px[2]);
                    rgb.push(px[1]);
                    rgb.push(px[0]);
                } else {
                    rgb.push(px[0]);
                    rgb.push(px[1]);
                    rgb.push(px[2]);
                }
            }
        }
        drop(mapped);
        readback.unmap();

        image::save_buffer(out_path, &rgb, self.width, self.height, image::ColorType::Rgb8)
            .map_err(|e| format!("Failed saving PNG {}: {e}", out_path.display()))?;
        Ok(())
    }

    fn upload_lut_3d(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        size: u32,
        data_f32: &[f32],
    ) -> wgpu::TextureView {
        let f16_bytes = f32_slice_to_f16_bytes(data_f32);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: size,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &f16_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 8),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: size,
            },
        );
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn upload_lut_1d(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        length: u32,
        data_f32: &[f32],
    ) -> wgpu::TextureView {
        let f16_bytes = f32_slice_to_f16_bytes(data_f32);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: length,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &f16_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(length * 8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: length,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn create_sized_resources(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Texture,
        wgpu::TextureView,
    ) {
        let buf_bytes = (width as u64) * (height as u64) * 16; // vec4<f32>
        let mk_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: buf_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let hud_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HudTex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hud_view = hud_tex.create_view(&wgpu::TextureViewDescriptor::default());
        (
            mk_buf("AccumBuf"),
            mk_buf("AlbedoBuf"),
            mk_buf("NormalBuf"),
            mk_buf("DenoiseABuf"),
            mk_buf("DenoiseBBuf"),
            hud_tex,
            hud_view,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_pt_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        pt_u: &wgpu::Buffer,
        bvh: &wgpu::Buffer,
        tri: &wgpu::Buffer,
        mat: &wgpu::Buffer,
        light: &wgpu::Buffer,
        sphere: &wgpu::Buffer,
        accum: &wgpu::Buffer,
        albedo: &wgpu::Buffer,
        normal: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("PtBG"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pt_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bvh.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tri.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mat.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: light.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: sphere.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: albedo.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: normal.as_entire_binding() },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_dn_bgs(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dn_u: &[wgpu::Buffer; 3],
        accum: &wgpu::Buffer,
        albedo: &wgpu::Buffer,
        normal: &wgpu::Buffer,
        dn_a: &wgpu::Buffer,
        dn_b: &wgpu::Buffer,
    ) -> [wgpu::BindGroup; 3] {
        // Ping-pong: accum -> dn_a -> dn_b -> dn_a
        let pairs = [(accum, dn_a), (dn_a, dn_b), (dn_b, dn_a)];
        std::array::from_fn(|i| {
            let (src, dst) = pairs[i];
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("DnBG_{i}")),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: dn_u[i].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: albedo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: normal.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: dst.as_entire_binding() },
                ],
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_disp_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        disp_u: &wgpu::Buffer,
        hdr_buf: &wgpu::Buffer,
        lut_agx: &wgpu::TextureView,
        lut_pbr: &wgpu::TextureView,
        lut_fc: &wgpu::TextureView,
        lut_samp: &wgpu::Sampler,
        hud_view: &wgpu::TextureView,
        hud_samp: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("DispBG"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: disp_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: hdr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(lut_agx) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(lut_pbr) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(lut_fc) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(lut_samp) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(hud_view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(hud_samp) },
            ],
        })
    }
}

fn bgl_uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
