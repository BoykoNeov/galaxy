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
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// The error a sink job may return: anything printable that can cross threads.
pub type JobError = Box<dyn Error + Send + Sync + 'static>;

/// A bounded pool of worker threads applying one job to every submitted item.
/// Dropping the sink without [`finish`](Self::finish) still joins the workers
/// but discards any error — call `finish` to hear about failures.
pub struct FrameSink<T: Send + 'static> {
    sender: Option<SyncSender<T>>,
    workers: Vec<JoinHandle<()>>,
    /// The first job failure, if any (fail-fast: later submits report it).
    failure: Arc<Mutex<Option<String>>>,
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
        let (sender, receiver) = sync_channel::<T>(capacity.max(1));
        let receiver = Arc::new(Mutex::new(receiver));
        let job: Arc<dyn Fn(T) -> Result<(), JobError> + Send + Sync> = Arc::new(job);
        let failure: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let handles = (0..workers.max(1))
            .map(|_| {
                let receiver = Arc::clone(&receiver);
                let job = Arc::clone(&job);
                let failure = Arc::clone(&failure);
                std::thread::spawn(move || worker_loop(&receiver, &*job, &failure))
            })
            .collect();
        FrameSink {
            sender: Some(sender),
            workers: handles,
            failure,
        }
    }

    /// Queue one item; blocks while the queue is full. Returns the first job
    /// failure seen so far instead of queueing behind a dead pipeline.
    pub fn submit(&self, item: T) -> Result<(), JobError> {
        if let Some(msg) = self.failure.lock().map_err(poisoned)?.as_ref() {
            return Err(msg.clone().into());
        }
        let sender = self
            .sender
            .as_ref()
            .ok_or_else(|| JobError::from("frame sink already finished"))?;
        sender
            .send(item)
            .map_err(|_| JobError::from("frame sink workers are gone"))
    }

    /// Close the queue, wait for every queued item to be processed, and report
    /// the first job failure (if any).
    pub fn finish(mut self) -> Result<(), JobError> {
        self.sender = None; // hang up: workers drain the queue and exit
        for h in self.workers.drain(..) {
            h.join()
                .map_err(|_| JobError::from("a frame sink worker panicked"))?;
        }
        match self.failure.lock().map_err(poisoned)?.take() {
            Some(msg) => Err(msg.into()),
            None => Ok(()),
        }
    }
}

impl<T: Send + 'static> Drop for FrameSink<T> {
    fn drop(&mut self) {
        self.sender = None;
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop<T>(
    receiver: &Mutex<Receiver<T>>,
    job: &(dyn Fn(T) -> Result<(), JobError> + Send + Sync),
    failure: &Mutex<Option<String>>,
) {
    loop {
        // Hold the lock only while waiting for the next item, so the other
        // workers can pick up their own while this one runs its job.
        let item = match receiver.lock() {
            Ok(rx) => rx.recv(),
            Err(_) => return,
        };
        let Ok(item) = item else {
            return; // sender hung up and the queue is drained
        };
        if let Err(e) = job(item) {
            if let Ok(mut slot) = failure.lock() {
                slot.get_or_insert_with(|| e.to_string());
            }
        }
    }
}

fn poisoned<E>(_: E) -> JobError {
    "frame sink lock poisoned".into()
}
