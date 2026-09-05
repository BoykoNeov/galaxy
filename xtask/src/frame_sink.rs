//! A bounded worker pool for the CPU tail of the movie pipeline (EXR write +
//! grade + PNG encode), so it overlaps the GPU render and spreads across cores.
//!
//! Measured 2026-09-05 on the 120k `spiral` FULL render: the GPU splat pass is
//! ~10 ms/frame while the serial EXR-write → bloom → local-tone → 16-bit PNG
//! tail is ~1.5 s/frame, so a 481-frame movie spent ~12 min in a loop that was
//! 99% single-threaded CPU work. Frames are independent, so the fix is a pool:
//! the render thread `submit`s each finished frame and moves on; `workers`
//! threads drain a bounded queue (`capacity` frames of backpressure — a 720p
//! `HdrImage` is ~15 MB, so the bound is what keeps a long movie from holding
//! every frame in memory while the CPU catches up).
//!
//! Output is byte-identical to the serial loop: each job is the same function
//! on the same frame, only the thread and the order change, and every frame is
//! written to its own index-named file.

use std::error::Error;

/// The error a sink job may return: anything printable that can cross threads.
pub type JobError = Box<dyn Error + Send + Sync + 'static>;

/// A bounded pool of worker threads applying one job to every submitted item.
/// Dropping the sink without [`finish`](Self::finish) still joins the workers
/// but discards any error — call `finish` to hear about failures.
pub struct FrameSink<T: Send + 'static> {
    _items: std::marker::PhantomData<T>,
}

impl<T: Send + 'static> FrameSink<T> {
    /// Spawn `workers` threads (clamped to at least 1) draining a queue that
    /// holds at most `capacity` pending items (clamped to at least 1) — a full
    /// queue blocks `submit`, which is the backpressure. `job` runs on every
    /// item, on whichever worker picks it up.
    pub fn new<F>(workers: usize, capacity: usize, job: F) -> Self
    where
        F: Fn(T) -> Result<(), JobError> + Send + Sync + 'static,
    {
        let _ = (workers, capacity, job);
        todo!("FrameSink::new")
    }

    /// Queue one item; blocks while the queue is full. Returns the first job
    /// failure seen so far instead of queueing behind a dead pipeline.
    pub fn submit(&self, item: T) -> Result<(), JobError> {
        let _ = item;
        todo!("FrameSink::submit")
    }

    /// Close the queue, wait for every queued item to be processed, and report
    /// the first job failure (if any).
    pub fn finish(self) -> Result<(), JobError> {
        todo!("FrameSink::finish")
    }
}
