//! [`GpuMortonBuilder`]: the GPU Morton + bounding-box build stage — stage 1 of the
//! GPU-resident LBVH build (DESIGN M4c).
//!
//! Given particle positions it computes, on the GPU (wgpu compute, **f32**), the root
//! bounding box and the per-particle 30-bit Morton codes + their three quantized lanes.
//! It is the GPU port of the prologue of [`galaxy_solvers::LbvhFlat::build`] and is gated
//! directly against the CPU reference [`galaxy_solvers::reference_morton`].
//!
//! ## Two passes, f32 throughout
//! 1. **bbox reduction** — a single workgroup grid-strides all positions into per-lane
//!    private min/max, then a fixed-order shared-memory tree reduction folds to lane 0,
//!    which writes the bbox. min/max never round and are order-independent, so this is
//!    bit-exact and deterministic with no float atomics (which WGSL lacks anyway).
//! 2. **quantize** — one invocation per particle reconstructs the exact CPU bbox
//!    convention (pad/floor/scale) in f32, then floors + clamps each axis to `[0, 1023]`
//!    and interleaves the three lanes into a 30-bit code.
//!
//! ## Scope (state plainly)
//! This proves **quantization + the reduction pattern**. It does **not** prove the tree
//! matches the reference: f32 codes diverge from the f64 reference near cell boundaries
//! (a straddling particle floors into an adjacent 1024³ cell), so the eventual GPU tree
//! *topology* can differ — the expected analogue of the θ-straddle in [`crate::GpuTree`],
//! not a bug. The real correctness check is the later θ→0 physics gate on the deferred
//! `GpuLbvh`. This stage's gates are structural + tolerance + determinism only.

use bytemuck::{Pod, Zeroable};

use galaxy_core::DVec3;

use crate::GpuError;

/// Reduction / quantization workgroup width. 256 is within the baseline wgpu limit and
/// the two `vec3` workgroup arrays (256·16 B each) sit well under the 16 KiB floor.
const WORKGROUP_SIZE: u32 = 256;

/// Two compute entry points sharing one bind group. `reduce` folds the bounding box in a
/// single workgroup (grid-stride → shared-memory tree reduce, fixed order → deterministic
/// and bit-exact, no float atomics). `quantize` reconstructs the **exact** CPU bbox
/// convention in f32 (`center`, `half = max(0.5·ext, 1e-12)·(1+1e-9)`, `scale = 1024/size`)
/// and emits each particle's three clamped lanes + interleaved 30-bit code.
///
/// The `(1+1e-9)` pad folds to `1.0` in f32 (below the ulp at 1.0); harmless — the top-edge
/// particle is caught by the `min(1023)` clamp instead of the pad's nudge, a ≤1-lane effect
/// the reference-agreement gate tolerates.
///
/// `pub(crate)` so the M4h [`crate::GpuLbvhFused`] can compile the *same* `reduce`/`quantize`
/// kernels onto its single fused device (one source of truth → the fuse runs identical code).
pub(crate) const SHADER: &str = r#"
struct Params { n: u32, pad0: u32, pad1: u32, pad2: u32 };
struct BBox { lo: vec4<f32>, hi: vec4<f32> };

@group(0) @binding(0) var<storage, read>       positions: array<vec4<f32>>; // xyz = pos
@group(0) @binding(1) var<storage, read_write> bbox: BBox;
@group(0) @binding(2) var<storage, read_write> lanes: array<vec4<u32>>;      // xyz = lanes
@group(0) @binding(3) var<storage, read_write> codes: array<u32>;
@group(0) @binding(4) var<uniform>             params: Params;

const WG: u32 = 256u;
const FMAX: f32 = 3.4028235e38;

var<workgroup> smin: array<vec3<f32>, WG>;
var<workgroup> smax: array<vec3<f32>, WG>;

// --- pass 1: single-workgroup bounding-box reduction -----------------------
@compute @workgroup_size(WG)
fn reduce(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = params.n;
    var lo = vec3<f32>( FMAX,  FMAX,  FMAX);
    var hi = vec3<f32>(-FMAX, -FMAX, -FMAX);
    // Grid-stride over the whole array in fixed order (min/max are order-independent).
    var i = lid.x;
    loop {
        if (i >= n) { break; }
        let p = positions[i].xyz;
        lo = min(lo, p);
        hi = max(hi, p);
        i = i + WG;
    }
    smin[lid.x] = lo;
    smax[lid.x] = hi;
    workgroupBarrier();
    // Fixed-order tree reduction to lane 0.
    var stride = WG / 2u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) {
            smin[lid.x] = min(smin[lid.x], smin[lid.x + stride]);
            smax[lid.x] = max(smax[lid.x], smax[lid.x + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid.x == 0u) {
        bbox.lo = vec4<f32>(smin[0], 0.0);
        bbox.hi = vec4<f32>(smax[0], 0.0);
    }
}

// --- Morton primitives (mirror galaxy_solvers::lbvh) -----------------------
fn expand10(vv: u32) -> u32 {
    var x = vv & 0x3ffu;
    x = (x | (x << 16u)) & 0x030000ffu;
    x = (x | (x << 8u))  & 0x0300f00fu;
    x = (x | (x << 4u))  & 0x030c30c3u;
    x = (x | (x << 2u))  & 0x09249249u;
    return x;
}
fn morton3(x: u32, y: u32, z: u32) -> u32 {
    return expand10(x) | (expand10(y) << 1u) | (expand10(z) << 2u);
}
// floor → clamp to [0, 1023], matching (v.floor().max(0.0) as u32).min(1023).
fn quant_lane(v: f32) -> u32 {
    let f = floor(v);
    if (f < 0.0) { return 0u; }
    if (f > 1023.0) { return 1023u; }
    return u32(f);
}

// --- pass 2: reconstruct bounds + quantize ---------------------------------
@compute @workgroup_size(WG)
fn quantize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) { return; }
    let lo = bbox.lo.xyz;
    let hi = bbox.hi.xyz;
    let center = 0.5 * (lo + hi);
    let d = hi - lo;
    let ext = max(max(d.x, d.y), d.z);
    let half = max(0.5 * ext, 1e-12) * (1.0 + 1e-9);
    let bmin = center - vec3<f32>(half, half, half);
    let scale = 1024.0 / (2.0 * half);
    let rel = (positions[i].xyz - bmin) * scale;
    let lx = quant_lane(rel.x);
    let ly = quant_lane(rel.y);
    let lz = quant_lane(rel.z);
    lanes[i] = vec4<u32>(lx, ly, lz, 0u);
    codes[i] = morton3(lx, ly, lz);
}
"#;

/// Uniform block mirroring the WGSL `Params` (16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    _pad: [u32; 3],
}

/// Result of the GPU Morton+bbox stage. `bbox_min`/`bbox_max` are the raw f32 reduction
/// output (for the reduction gate); `lanes`/`codes` are the quantized output feeding the
/// next stage (the GPU sort).
pub struct GpuMorton {
    /// Raw bounding-box low corner from the GPU reduction (f32, per axis).
    pub bbox_min: [f32; 3],
    /// Raw bounding-box high corner from the GPU reduction (f32, per axis).
    pub bbox_max: [f32; 3],
    /// Per-particle quantized lanes `[x, y, z]`, each in `[0, 1024)`.
    pub lanes: Vec<[u32; 3]>,
    /// Per-particle 60-bit Morton keys (G1c).
    pub codes: Vec<u64>,
}

/// GPU Morton + bounding-box build stage. Holds a reusable wgpu compute context built
/// once and driven per [`compute`](Self::compute) call; storage buffers grow lazily with
/// N. Same bring-up idiom as [`crate::GpuDirectSum`] (baseline storage-buffer compute, no
/// device features → no adapter narrowing).
pub struct GpuMortonBuilder {
    device: wgpu::Device,
    queue: wgpu::Queue,
    reduce_pipeline: wgpu::ComputePipeline,
    quantize_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    params_buf: wgpu::Buffer,
    bbox_buf: wgpu::Buffer,
    bbox_readback: wgpu::Buffer,
    // Storage grown lazily to the largest N seen; the bind group is rebuilt with it.
    pos_buf: Option<wgpu::Buffer>,
    lanes_buf: Option<wgpu::Buffer>,
    codes_buf: Option<wgpu::Buffer>,
    lanes_readback: Option<wgpu::Buffer>,
    codes_readback: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    capacity: usize,
}

/// Bytes of a `BBox` (two `vec4<f32>`).
const BBOX_BYTES: u64 = 32;

impl GpuMortonBuilder {
    /// Bring up a headless wgpu compute device and build the Morton+bbox pipelines.
    /// Returns a typed [`GpuError`] (never panics) when no adapter is available.
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, GpuError> {
        let crate::context::GpuContext { device, queue } = crate::context::gpu_context()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu-morton-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu-morton-bgl"),
            entries: &[
                storage(0, true),  // positions (read)
                storage(1, false), // bbox (read-write)
                storage(2, false), // lanes (read-write)
                storage(3, false), // codes (read-write)
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu-morton-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let make_pipeline = |entry: &str, label: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let reduce_pipeline = make_pipeline("reduce", "gpu-morton-reduce");
        let quantize_pipeline = make_pipeline("quantize", "gpu-morton-quantize");

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bbox_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-bbox"),
            size: BBOX_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bbox_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-bbox-readback"),
            size: BBOX_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(GpuMortonBuilder {
            device,
            queue,
            reduce_pipeline,
            quantize_pipeline,
            bgl,
            params_buf,
            bbox_buf,
            bbox_readback,
            pos_buf: None,
            lanes_buf: None,
            codes_buf: None,
            lanes_readback: None,
            codes_readback: None,
            bind_group: None,
            capacity: 0,
        })
    }

    /// Ensure the per-particle storage/readback buffers hold at least `n` bodies,
    /// (re)building the bind group when they are (re)allocated. Only grows. Caller
    /// guarantees `n > 0`.
    fn ensure_capacity(&mut self, n: usize) {
        if n <= self.capacity && self.bind_group.is_some() {
            return;
        }
        let pos_bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let lane_bytes = (n * std::mem::size_of::<[u32; 4]>()) as u64;
        let code_bytes = (n * std::mem::size_of::<u32>()) as u64;

        let pos = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-positions"),
            size: pos_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lanes = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-lanes"),
            size: lane_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let codes = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-codes"),
            size: code_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let lanes_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-lanes-readback"),
            size: lane_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let codes_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-morton-codes-readback"),
            size: code_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu-morton-bind-group"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pos.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.bbox_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lanes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: codes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.params_buf.as_entire_binding(),
                },
            ],
        });

        self.pos_buf = Some(pos);
        self.lanes_buf = Some(lanes);
        self.codes_buf = Some(codes);
        self.lanes_readback = Some(lanes_readback);
        self.codes_readback = Some(codes_readback);
        self.bind_group = Some(bind_group);
        self.capacity = n;
    }

    /// Compute the bounding box + Morton codes for `pos` on the GPU. `pos` may be empty
    /// (yields empty `lanes`/`codes` and a degenerate bbox with no dispatch).
    pub fn compute(&mut self, pos: &[DVec3]) -> GpuMorton {
        let _ = pos;
        todo!("G1c: 20-bit lanes, two-word keys")
    }
}
