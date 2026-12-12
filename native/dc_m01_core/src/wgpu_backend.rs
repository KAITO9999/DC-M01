//! Rust-first native GPU compute adapter using wgpu on the Vulkan backend.
//! This is a small f32 vector proof-of-execution, not a Qwen3.5 executor.

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

#[cfg(feature = "burn-wgpu-backend")]
use dc_m01_burn::{BurnWgpuRuntime, WgpuSetup};

const WORKGROUP_SIZE: u32 = 64;
const MAX_ELEMENTS: usize = 1_048_576;

const FUSED_SHADER: &str = r#"
struct Params {
    count: u32,
    operation: u32,
    operation2: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_values: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
fn apply(a: f32, b: f32, operation: u32) -> f32 {
    switch operation {
        case 0u: { return a + b; }
        case 1u: { return a - b; }
        case 2u: { return a * b; }
        case 3u: { return a / b; }
        case 4u: { return min(a, b); }
        case 5u: { return max(a, b); }
        default: { return 0.0; }
    }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.count) { return; }
    let a = lhs[index];
    let b = rhs[index];
    let intermediate = apply(a, b, params.operation);
    output_values[index] = apply(intermediate, b, params.operation2);
}
"#;

const VECTOR_SHADER: &str = r#"
struct Params {
    count: u32,
    operation: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0)
var<storage, read> lhs: array<f32>;

@group(0) @binding(1)
var<storage, read> rhs: array<f32>;

@group(0) @binding(2)
var<storage, read_write> output_values: array<f32>;

@group(0) @binding(3)
var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.count) {
        return;
    }

    let a = lhs[index];
    let b = rhs[index];
    switch params.operation {
        case 0u: { output_values[index] = a + b; }
        case 1u: { output_values[index] = a - b; }
        case 2u: { output_values[index] = a * b; }
        case 3u: { output_values[index] = a / b; }
        case 4u: { output_values[index] = min(a, b); }
        case 5u: { output_values[index] = max(a, b); }
        default: { output_values[index] = 0.0; }
    }
}
"#;

#[derive(Debug, Clone)]
pub struct WgpuAdapterReport {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
}

impl WgpuAdapterReport {
    fn from_info(info: &wgpu::AdapterInfo) -> Self {
        Self {
            name: info.name.clone(),
            vendor: info.vendor,
            device: info.device,
            device_type: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
        }
    }

    /// CPU devices are not accepted as a GPU candidate. Integrated GPUs are valid.
    pub fn is_hardware_gpu(&self) -> bool {
        self.device_type != "Cpu"
    }
}

#[derive(Debug)]
pub enum WgpuBackendError {
    AdapterUnavailable(String),
    DeviceRequest(String),
    InvalidInput(String),
    Mapping(String),
    Poll(String),
}

impl std::fmt::Display for WgpuBackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AdapterUnavailable(message) => write!(f, "adapter unavailable: {message}"),
            Self::DeviceRequest(message) => write!(f, "device request failed: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Self::Mapping(message) => write!(f, "GPU readback mapping failed: {message}"),
            Self::Poll(message) => write!(f, "GPU queue polling failed: {message}"),
        }
    }
}

impl std::error::Error for WgpuBackendError {}

/// One operation in a batched resident command submission.
#[repr(C)]
pub struct WgpuResidentBatchOperation {
    pub operation: i32,
    pub left: *const WgpuResidentBuffer,
    pub right: *const WgpuResidentBuffer,
    pub output: *const WgpuResidentBuffer,
    pub length: usize,
}

/// Opaque data allocation retained on the selected GPU until explicitly destroyed.
/// The owning executor must outlive every resident allocation.
pub struct WgpuResidentBuffer {
    capacity_elements: usize,
    buffer: wgpu::Buffer,
    readback: wgpu::Buffer,
}

struct VectorResources {
    capacity_elements: usize,
    input_a: wgpu::Buffer,
    input_b: wgpu::Buffer,
    output: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl VectorResources {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        capacity_elements: usize,
    ) -> Self {
        let buffer_size = (capacity_elements * std::mem::size_of::<f32>()) as u64;
        let input_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-vector-input-a-reusable"),
            size: buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let input_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-vector-input-b-reusable"),
            size: buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-vector-output-reusable"),
            size: buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-vector-params-reusable"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-vector-readback-reusable"),
            size: buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dc-m01-vector-bind-group-reusable"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        Self {
            capacity_elements,
            input_a,
            input_b,
            output,
            params,
            readback,
            bind_group,
        }
    }
}

pub struct WgpuVectorExecutor {
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    fused_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    resources: Mutex<Option<VectorResources>>,
    report: WgpuAdapterReport,
    timestamp_query_supported: bool,
    timestamp_query_enabled: AtomicBool,
    last_device_compute_duration_ns: Mutex<Option<u64>>,
    #[cfg(feature = "burn-wgpu-backend")]
    burn_runtime: Option<BurnWgpuRuntime>,
    #[cfg(feature = "burn-wgpu-backend")]
    burn_runtime_error: Option<String>,
}

impl WgpuVectorExecutor {
    /// Build an executor specifically on Vulkan. The instance/device/pipeline
    /// are retained for repeated execution; creation time is not inference time.
    pub fn new_vulkan() -> Result<Self, WgpuBackendError> {
        pollster::block_on(Self::new_vulkan_async())
    }

    async fn new_vulkan_async() -> Result<Self, WgpuBackendError> {
        let descriptor = wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        };
        let instance = wgpu::Instance::new(descriptor);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| WgpuBackendError::AdapterUnavailable(error.to_string()))?;

        let info = adapter.get_info();
        let report = WgpuAdapterReport::from_info(&info);
        if !report.is_hardware_gpu() {
            return Err(WgpuBackendError::AdapterUnavailable(format!(
                "wgpu selected a CPU adapter ({}) instead of a hardware GPU",
                report.name
            )));
        }

        let timestamp_query_supported =
            adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("dc-m01-wgpu-vulkan-device"),
            required_features: if timestamp_query_supported {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
            required_limits: adapter.limits(),
            experimental_features: Default::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        };
        let (device, queue) = adapter
            .request_device(&descriptor)
            .await
            .map_err(|error| WgpuBackendError::DeviceRequest(error.to_string()))?;

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dc-m01-vector-bind-group-layout"),
            entries: &[
                storage_layout_entry(0, true),
                storage_layout_entry(1, true),
                storage_layout_entry(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
            label: Some("dc-m01-vector-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dc-m01-vector-wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(VECTOR_SHADER)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dc-m01-vector-compute"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let fused_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dc-m01-vector-fused-wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(FUSED_SHADER)),
        });
        let fused_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dc-m01-vector-fused-compute"),
            layout: Some(&pipeline_layout),
            module: &fused_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        #[cfg(feature = "burn-wgpu-backend")]
        let (burn_runtime, burn_runtime_error) = match BurnWgpuRuntime::from_setup(WgpuSetup {
            instance: instance.clone(),
            adapter: adapter.clone(),
            device: device.clone(),
            queue: queue.clone(),
            backend: wgpu::Backend::Vulkan,
        }) {
            Ok(runtime) => (Some(runtime), None),
            Err(error) => (None, Some(format!("{error:?}"))),
        };

        Ok(Self {
            _instance: instance,
            device,
            queue,
            pipeline,
            fused_pipeline,
            bind_group_layout,
            resources: Mutex::new(None),
            report,
            timestamp_query_supported,
            timestamp_query_enabled: AtomicBool::new(false),
            last_device_compute_duration_ns: Mutex::new(None),
            #[cfg(feature = "burn-wgpu-backend")]
            burn_runtime,
            #[cfg(feature = "burn-wgpu-backend")]
            burn_runtime_error,
        })
    }

    pub fn adapter_report(&self) -> &WgpuAdapterReport {
        &self.report
    }

    pub fn last_device_compute_duration_ns(&self) -> Option<u64> {
        self.last_device_compute_duration_ns
            .lock()
            .ok()
            .and_then(|value| *value)
    }

    pub fn timestamp_query_supported(&self) -> bool {
        self.timestamp_query_supported
    }

    /// Wait for all previously submitted queue work without forcing a data readback.
    pub fn wait_idle(&self) -> Result<(), WgpuBackendError> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(30)),
            })
            .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
        Ok(())
    }

    #[cfg(feature = "burn-wgpu-backend")]
    pub fn burn_backend_name(&self) -> Option<&str> {
        self.burn_runtime
            .as_ref()
            .map(BurnWgpuRuntime::backend_name)
    }

    #[cfg(feature = "burn-wgpu-backend")]
    pub fn burn_matmul(
        &self,
        left: &[f32],
        right: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, WgpuBackendError> {
        match self.burn_runtime.as_ref() {
            Some(runtime) => runtime
                .matmul(left, right, rows, inner, cols)
                .map_err(|error| WgpuBackendError::InvalidInput(format!("{error:?}"))),
            None => Err(WgpuBackendError::DeviceRequest(
                self.burn_runtime_error
                    .clone()
                    .unwrap_or_else(|| "Burn WGPU runtime unavailable".to_owned()),
            )),
        }
    }

    pub fn set_timestamp_queries(&self, enabled: bool) -> bool {
        if enabled && !self.timestamp_query_supported {
            return false;
        }
        self.timestamp_query_enabled
            .store(enabled, Ordering::Relaxed);
        if !enabled {
            if let Ok(mut last) = self.last_device_compute_duration_ns.lock() {
                *last = None;
            }
        }
        true
    }

    /// Run one vector operation. Input/output use f32 to match broad mobile GPU support.
    pub fn vector_binary(
        &self,
        operation: u32,
        left: &[f32],
        right: &[f32],
    ) -> Result<Vec<f32>, WgpuBackendError> {
        if left.len() != right.len() {
            return Err(WgpuBackendError::InvalidInput(
                "input vectors must have equal lengths".to_string(),
            ));
        }
        if left.is_empty() {
            return Ok(Vec::new());
        }
        if left.len() > MAX_ELEMENTS {
            return Err(WgpuBackendError::InvalidInput(format!(
                "vector length exceeds {MAX_ELEMENTS}"
            )));
        }
        if operation > 5 {
            return Err(WgpuBackendError::InvalidInput(
                "operation must be in the inclusive range 0..=5".to_string(),
            ));
        }
        if left
            .iter()
            .chain(right.iter())
            .any(|value| !value.is_finite())
        {
            return Err(WgpuBackendError::InvalidInput(
                "operands must be finite".to_string(),
            ));
        }
        if operation == 3 && right.iter().any(|value| *value == 0.0) {
            return Err(WgpuBackendError::InvalidInput(
                "division by zero".to_string(),
            ));
        }

        let input_size = (left.len() * std::mem::size_of::<f32>()) as u64;
        let mut resources_guard = self.resources.lock().map_err(|_| {
            WgpuBackendError::Mapping("reusable GPU buffer lock was poisoned".to_string())
        })?;
        let capacity = left.len().next_power_of_two();
        let recreate = resources_guard
            .as_ref()
            .map(|resources| resources.capacity_elements < left.len())
            .unwrap_or(true);
        if recreate {
            *resources_guard = Some(VectorResources::new(
                &self.device,
                &self.bind_group_layout,
                capacity,
            ));
        }
        let resources = resources_guard.as_mut().ok_or_else(|| {
            WgpuBackendError::Mapping("reusable GPU buffers were not initialized".to_string())
        })?;

        let left_bytes = encode_f32(left);
        let right_bytes = encode_f32(right);
        self.queue.write_buffer(&resources.input_a, 0, &left_bytes);
        self.queue.write_buffer(&resources.input_b, 0, &right_bytes);
        let mut params_bytes = [0u8; 16];
        params_bytes[0..4].copy_from_slice(&(left.len() as u32).to_ne_bytes());
        params_bytes[4..8].copy_from_slice(&operation.to_ne_bytes());
        self.queue.write_buffer(&resources.params, 0, &params_bytes);

        let capture_timestamps = self.timestamp_query_enabled.load(Ordering::Relaxed);
        let timestamp_queries = capture_timestamps.then(|| {
            self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("dc-m01-vector-compute-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            })
        });
        let timestamp_resolve = timestamp_queries.as_ref().map(|_| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dc-m01-vector-timestamp-resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let timestamp_readback = timestamp_queries.as_ref().map(|_| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dc-m01-vector-timestamp-readback"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dc-m01-vector-command-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dc-m01-vector-compute-pass"),
                timestamp_writes: timestamp_queries.as_ref().map(|query_set| {
                    wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }
                }),
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &resources.bind_group, &[]);
            pass.dispatch_workgroups((left.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        if let (Some(query_set), Some(resolve_buffer), Some(readback_buffer)) = (
            timestamp_queries.as_ref(),
            timestamp_resolve.as_ref(),
            timestamp_readback.as_ref(),
        ) {
            encoder.resolve_query_set(query_set, 0..2, resolve_buffer, 0);
            encoder.copy_buffer_to_buffer(resolve_buffer, 0, readback_buffer, 0, 16);
        }
        encoder.copy_buffer_to_buffer(&resources.output, 0, &resources.readback, 0, input_size);
        let submission = self.queue.submit([encoder.finish()]);

        let slice = resources.readback.slice(..input_size);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(30)),
            })
            .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
        if let Some(timestamp_buffer) = timestamp_readback.as_ref() {
            let timestamp_slice = timestamp_buffer.slice(..16);
            let (timestamp_sender, timestamp_receiver) = mpsc::channel();
            timestamp_slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = timestamp_sender.send(result);
            });
            // The main submission was already waited above; mapping initiated now
            // requires a further poll to drive its callback to completion.
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(Duration::from_secs(30)),
                })
                .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
            let duration_ns = timestamp_receiver
                .recv_timeout(Duration::from_secs(30))
                .ok()
                .and_then(Result::ok)
                .and_then(|_| timestamp_slice.get_mapped_range().ok())
                .and_then(|mapped| {
                    if mapped.len() < 16 {
                        return None;
                    }
                    let begin = u64::from_ne_bytes(mapped[0..8].try_into().ok()?);
                    let end = u64::from_ne_bytes(mapped[8..16].try_into().ok()?);
                    drop(mapped);
                    (end >= begin).then(|| {
                        ((end - begin) as f64 * f64::from(self.queue.get_timestamp_period()))
                            .round() as u64
                    })
                });
            timestamp_buffer.unmap();
            if let Ok(mut last) = self.last_device_compute_duration_ns.lock() {
                *last = duration_ns;
            }
        } else if let Ok(mut last) = self.last_device_compute_duration_ns.lock() {
            *last = None;
        }
        receiver
            .recv_timeout(Duration::from_secs(30))
            .map_err(|error| WgpuBackendError::Mapping(error.to_string()))?
            .map_err(|error| WgpuBackendError::Mapping(error.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|error| WgpuBackendError::Mapping(error.to_string()))?;
        let result = mapped
            .chunks_exact(4)
            .take(left.len())
            .map(|bytes| f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect::<Vec<_>>();
        drop(mapped);
        resources.readback.unmap();

        if result.len() != left.len() || result.iter().any(|value| !value.is_finite()) {
            return Err(WgpuBackendError::Mapping(
                "readback length mismatch or non-finite GPU output".to_string(),
            ));
        }
        Ok(result)
    }

    /// Allocate one reusable GPU-resident f32 data buffer.
    pub fn resident_buffer_create(
        &self,
        capacity_elements: usize,
    ) -> Result<WgpuResidentBuffer, WgpuBackendError> {
        if capacity_elements == 0 || capacity_elements > MAX_ELEMENTS {
            return Err(WgpuBackendError::InvalidInput(format!(
                "resident buffer capacity must be in 1..={MAX_ELEMENTS}"
            )));
        }
        let bytes = (capacity_elements * std::mem::size_of::<f32>()) as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-resident-storage-buffer"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-resident-readback-buffer"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(WgpuResidentBuffer {
            capacity_elements,
            buffer,
            readback,
        })
    }

    /// Upload only when caller changes host data; subsequent compute calls keep it resident.
    pub fn resident_upload(
        &self,
        target: &WgpuResidentBuffer,
        values: &[f32],
    ) -> Result<(), WgpuBackendError> {
        if values.is_empty() || values.len() > target.capacity_elements {
            return Err(WgpuBackendError::InvalidInput(
                "resident upload length is outside buffer capacity".to_string(),
            ));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(WgpuBackendError::InvalidInput(
                "resident upload values must be finite".to_string(),
            ));
        }
        self.queue
            .write_buffer(&target.buffer, 0, &encode_f32(values));
        Ok(())
    }

    /// Dispatch a binary operation using three resident allocations; no vector upload/readback occurs here.
    pub fn resident_execute(
        &self,
        operation: u32,
        left: &WgpuResidentBuffer,
        right: &WgpuResidentBuffer,
        output: &WgpuResidentBuffer,
        length: usize,
    ) -> Result<(), WgpuBackendError> {
        if length == 0
            || length > MAX_ELEMENTS
            || length > left.capacity_elements
            || length > right.capacity_elements
            || length > output.capacity_elements
        {
            return Err(WgpuBackendError::InvalidInput(
                "resident execution length exceeds a buffer capacity".to_string(),
            ));
        }
        if operation > 5 {
            return Err(WgpuBackendError::InvalidInput(
                "operation must be in the inclusive range 0..=5".to_string(),
            ));
        }
        if std::ptr::eq(left, output) || std::ptr::eq(right, output) {
            return Err(WgpuBackendError::InvalidInput(
                "resident output must not alias either input".to_string(),
            ));
        }
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-resident-dispatch-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut params_bytes = [0u8; 16];
        params_bytes[0..4].copy_from_slice(&(length as u32).to_ne_bytes());
        params_bytes[4..8].copy_from_slice(&operation.to_ne_bytes());
        self.queue.write_buffer(&params, 0, &params_bytes);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dc-m01-resident-operation-bind-group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: left.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: right.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dc-m01-resident-command-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dc-m01-resident-compute-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((length as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Encode multiple dependent resident operations and submit their command buffer once.
    pub fn resident_execute_batch(
        &self,
        operations: &[(
            u32,
            &WgpuResidentBuffer,
            &WgpuResidentBuffer,
            &WgpuResidentBuffer,
            usize,
        )],
    ) -> Result<(), WgpuBackendError> {
        if operations.is_empty() || operations.len() > 64 {
            return Err(WgpuBackendError::InvalidInput(
                "batch must contain 1..=64 operations".to_string(),
            ));
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dc-m01-resident-batch-encoder"),
            });
        for (operation, left, right, output, length) in operations {
            if *length == 0
                || *length > MAX_ELEMENTS
                || *length > left.capacity_elements
                || *length > right.capacity_elements
                || *length > output.capacity_elements
            {
                return Err(WgpuBackendError::InvalidInput(
                    "batch operation length exceeds buffer capacity".to_string(),
                ));
            }
            if *operation > 5 {
                return Err(WgpuBackendError::InvalidInput(
                    "batch operation code must be in 0..=5".to_string(),
                ));
            }
            if std::ptr::eq(*left, *output) || std::ptr::eq(*right, *output) {
                return Err(WgpuBackendError::InvalidInput(
                    "batch output must not alias either input".to_string(),
                ));
            }
            let params = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dc-m01-resident-batch-params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut bytes = [0u8; 16];
            bytes[0..4].copy_from_slice(&(*length as u32).to_ne_bytes());
            bytes[4..8].copy_from_slice(&operation.to_ne_bytes());
            self.queue.write_buffer(&params, 0, &bytes);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dc-m01-resident-batch-bind-group"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: left.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: right.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dc-m01-resident-batch-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((*length as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Fuse two elementwise binary operations into one GPU dispatch.
    /// The expression is op2(op1(lhs[i], rhs[i]), rhs[i]); no intermediate buffer or submit.
    pub fn resident_execute_fused2(
        &self,
        operation1: u32,
        operation2: u32,
        left: &WgpuResidentBuffer,
        right: &WgpuResidentBuffer,
        output: &WgpuResidentBuffer,
        length: usize,
    ) -> Result<(), WgpuBackendError> {
        if length == 0
            || length > MAX_ELEMENTS
            || length > left.capacity_elements
            || length > right.capacity_elements
            || length > output.capacity_elements
        {
            return Err(WgpuBackendError::InvalidInput(
                "fused execution length exceeds a buffer capacity".to_string(),
            ));
        }
        if operation1 > 5 || operation2 > 5 {
            return Err(WgpuBackendError::InvalidInput(
                "fused operation codes must be in 0..=5".to_string(),
            ));
        }
        if std::ptr::eq(left, output) || std::ptr::eq(right, output) {
            return Err(WgpuBackendError::InvalidInput(
                "fused output must not alias either input".to_string(),
            ));
        }
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dc-m01-resident-fused-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&(length as u32).to_ne_bytes());
        bytes[4..8].copy_from_slice(&operation1.to_ne_bytes());
        bytes[8..12].copy_from_slice(&operation2.to_ne_bytes());
        self.queue.write_buffer(&params, 0, &bytes);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dc-m01-resident-fused-bind-group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: left.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: right.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dc-m01-resident-fused-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dc-m01-resident-fused-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fused_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((length as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Explicitly read a resident allocation to the host; no readback occurs before this call.
    pub fn resident_read(
        &self,
        source: &WgpuResidentBuffer,
        length: usize,
    ) -> Result<Vec<f32>, WgpuBackendError> {
        if length == 0 || length > source.capacity_elements {
            return Err(WgpuBackendError::InvalidInput(
                "resident read length is outside buffer capacity".to_string(),
            ));
        }
        let size = (length * std::mem::size_of::<f32>()) as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dc-m01-resident-readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(&source.buffer, 0, &source.readback, 0, size);
        let submission = self.queue.submit([encoder.finish()]);
        let slice = source.readback.slice(..size);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(30)),
            })
            .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
        receiver
            .recv_timeout(Duration::from_secs(30))
            .map_err(|error| WgpuBackendError::Mapping(error.to_string()))?
            .map_err(|error| WgpuBackendError::Mapping(error.to_string()))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| WgpuBackendError::Mapping(error.to_string()))?;
        let values = mapped
            .chunks_exact(4)
            .take(length)
            .map(|bytes| f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect::<Vec<_>>();
        drop(mapped);
        source.readback.unmap();
        if values.len() != length || values.iter().any(|value| !value.is_finite()) {
            return Err(WgpuBackendError::Mapping(
                "resident readback returned invalid values".to_string(),
            ));
        }
        Ok(values)
    }

    /// A small task-level GPU proof. This does not imply general model support.
    pub fn verify_vector_add(&self) -> Result<(), WgpuBackendError> {
        let left = [1.25f32, -2.0, 3.5, 0.125];
        let right = [0.75f32, 0.5, -1.5, 0.375];
        let output = self.vector_binary(0, &left, &right)?;
        for index in 0..left.len() {
            let expected = left[index] + right[index];
            if (output[index] - expected).abs() > 1e-5 {
                return Err(WgpuBackendError::Mapping(format!(
                    "GPU/CPU parity mismatch at index {index}: {} != {expected}",
                    output[index]
                )));
            }
        }
        Ok(())
    }
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn encode_f32(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_classification_does_not_promote_software_cpu_to_gpu() {
        let cpu = WgpuAdapterReport {
            name: "software".to_string(),
            vendor: 0,
            device: 0,
            device_type: "Cpu".to_string(),
            backend: "Vulkan".to_string(),
            driver: String::new(),
            driver_info: String::new(),
        };
        let integrated = WgpuAdapterReport {
            device_type: "IntegratedGpu".to_string(),
            ..cpu.clone()
        };
        let discrete = WgpuAdapterReport {
            device_type: "DiscreteGpu".to_string(),
            ..cpu.clone()
        };
        assert!(!cpu.is_hardware_gpu());
        assert!(integrated.is_hardware_gpu());
        assert!(discrete.is_hardware_gpu());
    }

    #[test]
    fn shader_declares_expected_workgroup_size_and_operation_codes() {
        assert!(VECTOR_SHADER.contains("@workgroup_size(64)"));
        assert!(VECTOR_SHADER.contains("case 0u"));
        assert!(VECTOR_SHADER.contains("case 5u"));
        assert!(FUSED_SHADER.contains("operation2"));
        assert_eq!(WORKGROUP_SIZE, 64);
    }

    #[test]
    fn burn_wgpu_output_length_is_checked_before_copying_to_ffi_buffer() {
        assert!(validate_burn_output_length(&[1.0, 2.0], 2).is_ok());
        assert!(validate_burn_output_length(&[1.0], 2).is_err());
        assert!(validate_burn_output_length(&[1.0, 2.0, 3.0], 2).is_err());
    }

    #[test]
    fn encode_f32_is_native_endian_and_contiguous() {
        let bytes = encode_f32(&[1.0, -2.0]);
        assert_eq!(&bytes[0..4], &1.0f32.to_ne_bytes());
        assert_eq!(&bytes[4..8], &(-2.0f32).to_ne_bytes());
    }
}

use std::cell::RefCell;
use std::ffi::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};

thread_local! {
    static WGPU_LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_wgpu_last_error(message: impl Into<String>) {
    WGPU_LAST_ERROR.with(|slot| *slot.borrow_mut() = message.into());
}

#[unsafe(no_mangle)]
pub extern "C" fn dc_wgpu_create_vulkan() -> *mut WgpuVectorExecutor {
    let created = catch_unwind(AssertUnwindSafe(WgpuVectorExecutor::new_vulkan));
    match created {
        Ok(Ok(executor)) => {
            set_wgpu_last_error("");
            Box::into_raw(Box::new(executor))
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            std::ptr::null_mut()
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|value| value.to_string())
                })
                .unwrap_or_else(|| "unknown panic while creating wgpu executor".to_string());
            set_wgpu_last_error(message);
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// handle must be null or a live handle previously returned by dc_wgpu_create_vulkan().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_destroy_vulkan(handle: *mut WgpuVectorExecutor) {
    if !handle.is_null() {
        // SAFETY: ownership of the Box is transferred back exactly once by the caller.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
/// If buffer is non-null and capacity > 0, it must reference capacity writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_last_error(buffer: *mut c_char, capacity: usize) -> usize {
    WGPU_LAST_ERROR.with(|slot| {
        let message = slot.borrow();
        let bytes = message.as_bytes();
        let required = bytes.len();
        if !buffer.is_null() && capacity > 0 {
            let copied = required.min(capacity - 1);
            // SAFETY: the caller guarantees the buffer is writable for capacity bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast::<u8>(), copied);
                *buffer.add(copied) = 0;
            }
        }
        required
    })
}

/// # Safety
/// handle must be live. name_buffer must reference name_capacity writable bytes
/// when non-null and name_capacity > 0. Scalar output pointers may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_get_adapter_info(
    handle: *const WgpuVectorExecutor,
    name_buffer: *mut c_char,
    name_capacity: usize,
    device_type: *mut i32,
    vendor: *mut u32,
    device: *mut u32,
    backend: *mut i32,
) -> i32 {
    if handle.is_null() {
        set_wgpu_last_error("invalid wgpu executor handle");
        return -1;
    }
    // SAFETY: the caller supplies a live handle returned by dc_wgpu_create_vulkan().
    let report = unsafe { &(*handle).report };
    if !name_buffer.is_null() && name_capacity > 0 {
        let bytes = report.name.as_bytes();
        let copied = bytes.len().min(name_capacity - 1);
        // SAFETY: caller guarantees name_capacity writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), name_buffer.cast::<u8>(), copied);
            *name_buffer.add(copied) = 0;
        }
    }
    let device_code = match report.device_type.as_str() {
        "IntegratedGpu" => 1,
        "DiscreteGpu" => 2,
        "VirtualGpu" => 3,
        "Cpu" => 4,
        _ => 0,
    };
    if !device_type.is_null() {
        unsafe {
            *device_type = device_code;
        }
    }
    if !vendor.is_null() {
        unsafe {
            *vendor = report.vendor;
        }
    }
    if !device.is_null() {
        unsafe {
            *device = report.device;
        }
    }
    if !backend.is_null() {
        unsafe {
            *backend = 1;
        }
    }
    0
}

/// # Safety
/// handle must be live. Returns an owned resident handle or null on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_timestamp_query_supported(
    handle: *const WgpuVectorExecutor,
) -> i32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: the caller supplies a live executor handle.
    i32::from(unsafe { &*handle }.timestamp_query_supported())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_set_timestamp_queries(
    handle: *const WgpuVectorExecutor,
    enabled: i32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    // SAFETY: the caller supplies a live executor handle.
    if unsafe { &*handle }.set_timestamp_queries(enabled != 0) {
        0
    } else {
        -2
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_last_device_compute_duration_ns(
    handle: *const WgpuVectorExecutor,
    output: *mut u64,
) -> i32 {
    if handle.is_null() || output.is_null() {
        return -1;
    }
    // SAFETY: the caller supplies a live executor and writable output pointer.
    match unsafe { &*handle }.last_device_compute_duration_ns() {
        Some(value) => {
            unsafe { *output = value };
            0
        }
        None => -2,
    }
}

/// # Safety
/// handle must be a live executor handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_wait_idle(handle: *const WgpuVectorExecutor) -> i32 {
    if handle.is_null() {
        set_wgpu_last_error("null wgpu executor handle");
        return -1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe { (&*handle).wait_idle() }));
    match result {
        Ok(Ok(())) => {
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -4
        }
        Err(_) => {
            set_wgpu_last_error("panic while waiting for GPU queue");
            -5
        }
    }
}

/// # Safety
/// handle must be a live executor handle.
#[cfg(feature = "burn-wgpu-backend")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_burn_available(handle: *const WgpuVectorExecutor) -> i32 {
    if handle.is_null() {
        return 0;
    }
    let executor = unsafe { &*handle };
    match executor.burn_runtime.as_ref() {
        Some(_) => 1,
        None => {
            set_wgpu_last_error(
                executor
                    .burn_runtime_error
                    .as_deref()
                    .unwrap_or("Burn WGPU runtime unavailable"),
            );
            0
        }
    }
}

fn validate_burn_output_length(
    values: &[f32],
    expected_output: usize,
) -> Result<(), WgpuBackendError> {
    if values.len() != expected_output {
        return Err(WgpuBackendError::InvalidInput(format!(
            "Burn WGPU returned {} output elements; expected {expected_output}",
            values.len(),
        )));
    }
    Ok(())
}

/// # Safety
/// handle must be live and all tensor pointers must reference valid caller-owned buffers.
#[cfg(feature = "burn-wgpu-backend")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_burn_matmul(
    handle: *const WgpuVectorExecutor,
    left: *const f32,
    left_len: usize,
    right: *const f32,
    right_len: usize,
    rows: usize,
    inner: usize,
    cols: usize,
    output: *mut f32,
    output_capacity: usize,
) -> i32 {
    if handle.is_null() || left.is_null() || right.is_null() || output.is_null() {
        set_wgpu_last_error("null Burn matmul handle or buffer");
        return -1;
    }
    let Some(expected_left) = rows.checked_mul(inner) else {
        return -1;
    };
    let Some(expected_right) = inner.checked_mul(cols) else {
        return -1;
    };
    let Some(expected_output) = rows.checked_mul(cols) else {
        return -1;
    };
    if rows == 0
        || inner == 0
        || cols == 0
        || expected_left > MAX_ELEMENTS
        || expected_right > MAX_ELEMENTS
        || expected_output > MAX_ELEMENTS
        || left_len != expected_left
        || right_len != expected_right
        || output_capacity < expected_output
    {
        set_wgpu_last_error("invalid Burn matmul shape or buffer length");
        return -1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let left_values = unsafe { std::slice::from_raw_parts(left, left_len) };
        let right_values = unsafe { std::slice::from_raw_parts(right, right_len) };
        if left_values
            .iter()
            .chain(right_values)
            .any(|value| !value.is_finite())
        {
            return Err(WgpuBackendError::InvalidInput(
                "non-finite Burn matmul input".to_owned(),
            ));
        }
        unsafe { &*handle }.burn_matmul(left_values, right_values, rows, inner, cols)
    }));
    match result {
        Ok(Ok(values)) => {
            if let Err(error) = validate_burn_output_length(&values, expected_output) {
                set_wgpu_last_error(error.to_string());
                return -3;
            }
            let output_values = unsafe { std::slice::from_raw_parts_mut(output, expected_output) };
            output_values.copy_from_slice(&values);
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -3
        }
        Err(_) => {
            set_wgpu_last_error("panic during Burn WGPU matmul");
            -4
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_resident_create(
    handle: *const WgpuVectorExecutor,
    capacity: usize,
) -> *mut WgpuResidentBuffer {
    if handle.is_null() {
        set_wgpu_last_error("invalid wgpu executor handle");
        return std::ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        (&*handle).resident_buffer_create(capacity)
    }));
    match result {
        Ok(Ok(buffer)) => {
            set_wgpu_last_error("");
            Box::into_raw(Box::new(buffer))
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            std::ptr::null_mut()
        }
        Err(_) => {
            set_wgpu_last_error("panic while creating resident buffer");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// buffer must be null or a live resident handle returned by dc_wgpu_resident_create().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_resident_destroy(buffer: *mut WgpuResidentBuffer) {
    if !buffer.is_null() {
        drop(unsafe { Box::from_raw(buffer) });
    }
}

/// # Safety
/// executor and buffer must be live; values must point to length readable f32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_resident_upload(
    handle: *const WgpuVectorExecutor,
    buffer: *const WgpuResidentBuffer,
    values: *const f32,
    length: usize,
) -> i32 {
    if handle.is_null() || buffer.is_null() || values.is_null() {
        set_wgpu_last_error("null resident upload handle or pointer");
        return -1;
    }
    let data = unsafe { std::slice::from_raw_parts(values, length) };
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        (&*handle).resident_upload(&*buffer, data)
    }));
    match result {
        Ok(Ok(())) => {
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -4
        }
        Err(_) => {
            set_wgpu_last_error("panic during resident upload");
            -5
        }
    }
}

/// # Safety
/// executor and all resident buffers must be live and owned by that executor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_resident_execute(
    handle: *const WgpuVectorExecutor,
    operation: i32,
    left: *const WgpuResidentBuffer,
    right: *const WgpuResidentBuffer,
    output: *const WgpuResidentBuffer,
    length: usize,
) -> i32 {
    if handle.is_null() || left.is_null() || right.is_null() || output.is_null() {
        set_wgpu_last_error("null resident execution handle");
        return -1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        (&*handle).resident_execute(operation as u32, &*left, &*right, &*output, length)
    }));
    match result {
        Ok(Ok(())) => {
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -4
        }
        Err(_) => {
            set_wgpu_last_error("panic during resident execution");
            -5
        }
    }
}

/// # Safety
/// operations points to operation_count valid records; each referenced buffer is live
/// and belongs to executor. The operation_count must be 1..=64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_resident_execute_batch(
    handle: *const WgpuVectorExecutor,
    operations: *const WgpuResidentBatchOperation,
    operation_count: usize,
) -> i32 {
    if handle.is_null() || operations.is_null() {
        set_wgpu_last_error("null resident batch handle");
        return -1;
    }
    if !(1..=64).contains(&operation_count) {
        set_wgpu_last_error("batch operation count must be in 1..=64");
        return -2;
    }
    let rows = unsafe { std::slice::from_raw_parts(operations, operation_count) };
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        let mut refs = Vec::with_capacity(rows.len());
        for row in rows {
            if row.left.is_null() || row.right.is_null() || row.output.is_null() {
                return Err(WgpuBackendError::InvalidInput(
                    "null batch buffer handle".to_string(),
                ));
            }
            refs.push((
                row.operation as u32,
                &*row.left,
                &*row.right,
                &*row.output,
                row.length,
            ));
        }
        (&*handle).resident_execute_batch(&refs)
    }));
    match result {
        Ok(Ok(())) => {
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -4
        }
        Err(_) => {
            set_wgpu_last_error("panic during resident batch execution");
            -5
        }
    }
}

/// # Safety
/// executor and all buffers must be live and owned by executor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_resident_execute_fused2(
    handle: *const WgpuVectorExecutor,
    operation1: i32,
    operation2: i32,
    left: *const WgpuResidentBuffer,
    right: *const WgpuResidentBuffer,
    output: *const WgpuResidentBuffer,
    length: usize,
) -> i32 {
    if handle.is_null() || left.is_null() || right.is_null() || output.is_null() {
        set_wgpu_last_error("null fused execution handle");
        return -1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        (&*handle).resident_execute_fused2(
            operation1 as u32,
            operation2 as u32,
            &*left,
            &*right,
            &*output,
            length,
        )
    }));
    match result {
        Ok(Ok(())) => {
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -4
        }
        Err(_) => {
            set_wgpu_last_error("panic during fused resident execution");
            -5
        }
    }
}

/// # Safety
/// executor and buffer must be live; output must point to length writable f32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_resident_read(
    handle: *const WgpuVectorExecutor,
    buffer: *const WgpuResidentBuffer,
    output: *mut f32,
    length: usize,
) -> i32 {
    if handle.is_null() || buffer.is_null() || output.is_null() {
        set_wgpu_last_error("null resident read handle or pointer");
        return -1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        (&*handle).resident_read(&*buffer, length)
    }));
    match result {
        Ok(Ok(values)) => {
            unsafe { std::slice::from_raw_parts_mut(output, length) }.copy_from_slice(&values);
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -4
        }
        Err(_) => {
            set_wgpu_last_error("panic during resident readback");
            -5
        }
    }
}

/// # Safety
/// handle must be live. For length > 0, input pointers must reference length
/// readable f32 values and output must reference length writable f32 values.
/// The three buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dc_wgpu_vector_binary(
    handle: *const WgpuVectorExecutor,
    operation: i32,
    left: *const f32,
    right: *const f32,
    output: *mut f32,
    length: usize,
) -> i32 {
    if handle.is_null() {
        set_wgpu_last_error("invalid wgpu executor handle");
        return -1;
    }
    if length > MAX_ELEMENTS {
        set_wgpu_last_error("vector length exceeds the backend limit");
        return -2;
    }
    if length == 0 {
        return 0;
    }
    if left.is_null() || right.is_null() || output.is_null() {
        set_wgpu_last_error("null vector buffer pointer");
        return -1;
    }
    if !(0..=5).contains(&operation) {
        set_wgpu_last_error("unsupported vector operation");
        return -3;
    }
    // SAFETY: the caller guarantees readable input buffers of the supplied length.
    let lhs = unsafe { std::slice::from_raw_parts(left, length) };
    let rhs = unsafe { std::slice::from_raw_parts(right, length) };
    let executed = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the caller supplied a live executor handle.
        let executor = unsafe { &*handle };
        executor.vector_binary(operation as u32, lhs, rhs)
    }));
    match executed {
        Ok(Ok(values)) => {
            unsafe { std::slice::from_raw_parts_mut(output, length) }.copy_from_slice(&values);
            set_wgpu_last_error("");
            0
        }
        Ok(Err(error)) => {
            set_wgpu_last_error(error.to_string());
            -4
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|value| value.to_string())
                })
                .unwrap_or_else(|| "unknown panic during wgpu execution".to_string());
            set_wgpu_last_error(message);
            -5
        }
    }
}
