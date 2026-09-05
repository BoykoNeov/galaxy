//! One shared headless wgpu device for the whole render crate (HURDLES H10).
//!
//! [`crate::Renderer::new`] used to bring up its **own** `Instance` → `Adapter`
//! → `Device` on every call. Under libtest, a binary's GPU tests run on
//! parallel threads, so several `request_adapter` calls raced at once and a
//! *different random test* failed each gate run with
//! `MissingFeature("FLOAT32_BLENDABLE")` — the adapter probe itself was what
//! raced, not the feature. The workaround was `--test-threads=1` for this crate
//! alone. `galaxy-gpu` solved the same problem with a process-wide `OnceLock`
//! (`gpu/src/context.rs`); this is the same fix, kept separate because the
//! render device needs `FLOAT32_BLENDABLE` (additive blending into the
//! `Rgba32Float` accumulation target) and the compute device deliberately
//! requests no features.
//!
//! `wgpu::Device` / `wgpu::Queue` are `Arc`-backed, so a clone is a cheap
//! handle to the same device; `OnceLock::get_or_init` runs the bring-up once
//! and later (or concurrent) callers block until it is ready. A failed probe
//! (no adapter, missing feature) is cached too, so a headless box fails fast on
//! every call rather than re-probing.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::RenderError;

/// The shared device + queue every [`crate::Renderer`] renders through.
#[derive(Clone)]
pub(crate) struct RenderContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
}

/// How many wgpu devices this crate has actually created this process — the
/// shared-context contract is that it stays at 1 however many `Renderer`s get
/// built. Written by every build; read by the module test only.
static DEVICE_CREATIONS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn device_creations() -> usize {
    DEVICE_CREATIONS.load(Ordering::Relaxed)
}

/// The process-wide render context: created on first call, cached, and handed
/// out as a clone thereafter. Returns a typed [`RenderError`] (never panics)
/// when no adapter or the required feature is unavailable.
pub(crate) fn render_context() -> Result<RenderContext, RenderError> {
    static CTX: OnceLock<Result<RenderContext, RenderError>> = OnceLock::new();
    CTX.get_or_init(|| pollster::block_on(create_async()))
        .clone()
}

async fn create_async() -> Result<RenderContext, RenderError> {
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None, // headless
            force_fallback_adapter: false,
        })
        .await
        .map_err(|_| RenderError::NoAdapter)?;

    if !adapter
        .features()
        .contains(wgpu::Features::FLOAT32_BLENDABLE)
    {
        return Err(RenderError::MissingFeature("FLOAT32_BLENDABLE".to_string()));
    }

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("galaxy-render-shared-device"),
            required_features: wgpu::Features::FLOAT32_BLENDABLE,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|e| RenderError::Device(e.to_string()))?;

    // Count only a *successful* creation — a failed probe must not tick this,
    // and the `OnceLock` guarantees this runs at most once.
    DEVICE_CREATIONS.fetch_add(1, Ordering::Relaxed);
    Ok(RenderContext { device, queue })
}

impl Clone for RenderError {
    fn clone(&self) -> Self {
        match self {
            RenderError::NoAdapter => RenderError::NoAdapter,
            RenderError::MissingFeature(s) => RenderError::MissingFeature(s.clone()),
            RenderError::Device(s) => RenderError::Device(s.clone()),
            RenderError::BufferMap(s) => RenderError::BufferMap(s.clone()),
            RenderError::Config(s) => RenderError::Config(s.clone()),
            RenderError::Exr(s) => RenderError::Exr(s.clone()),
            // `io::Error` is not `Clone`; a cached I/O failure re-surfaces as
            // its message (it cannot arise from the device probe anyway).
            RenderError::Io(e) => RenderError::Device(format!("io: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Renderer;

    /// The H10 contract: however many renderers are built — here two, on top of
    /// whatever other tests in this binary already built — the wgpu device is
    /// created exactly once. Red against the `todo!()` stub (the first
    /// `Renderer::new` panics); green once `create_async` builds and caches
    /// one device.
    #[test]
    fn render_device_is_created_once_and_shared() {
        let _a = Renderer::new().expect("wgpu adapter with FLOAT32_BLENDABLE required");
        let _b = Renderer::new().expect("wgpu adapter with FLOAT32_BLENDABLE required");
        assert_eq!(
            device_creations(),
            1,
            "the shared render device must be created exactly once and reused"
        );
    }
}
