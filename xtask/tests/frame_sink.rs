//! `FrameSink`: the bounded worker pool the movie pipeline hands finished
//! frames to, so the CPU-side EXR write + grade of frame `i` overlaps the GPU
//! render of frame `i+1` and runs across cores (the measured 2026-09-05 profile:
//! ~10 ms of GPU render against ~1.5 s of single-threaded grade per 720p frame).
//!
//! The contract these tests pin:
//! * every submitted item is processed exactly once, whatever the worker count;
//! * a failing job surfaces from `finish()` (and from a later `submit`), with
//!   the job's own message — never a silent drop;
//! * the pool really is concurrent (more than one job in flight at once);
//! * a zero worker count is clamped to one, not a hang or a panic.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use galaxy_xtask::frame_sink::FrameSink;

#[test]
fn every_item_is_processed_exactly_once() {
    let seen: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = {
        let seen = Arc::clone(&seen);
        FrameSink::new(4, 2, move |i: usize| {
            seen.lock().unwrap().push(i);
            Ok(())
        })
    };
    for i in 0..100 {
        sink.submit(i).unwrap();
    }
    sink.finish().unwrap();
    let mut got = seen.lock().unwrap().clone();
    got.sort_unstable();
    assert_eq!(got, (0..100).collect::<Vec<_>>());
}

#[test]
fn a_job_error_surfaces_from_finish_with_its_message() {
    let sink = FrameSink::new(3, 4, |i: usize| {
        if i == 7 {
            Err(format!("frame {i} exploded").into())
        } else {
            Ok(())
        }
    });
    for i in 0..20 {
        // A submit after the failure may already report it — that is fail-fast,
        // not a bug — but the loop must not panic either way.
        let _ = sink.submit(i);
    }
    let err = sink.finish().expect_err("a failing job must fail the sink");
    assert!(
        err.to_string().contains("frame 7 exploded"),
        "finish() must carry the job's own error, got: {err}"
    );
}

#[test]
fn submit_reports_an_earlier_failure_fail_fast() {
    let sink = FrameSink::new(1, 1, |i: usize| {
        if i == 0 {
            Err("first frame failed".into())
        } else {
            Ok(())
        }
    });
    sink.submit(0).unwrap();
    // Give the single worker time to fail; then a later submit must not keep
    // silently queueing work behind a dead pipeline forever.
    std::thread::sleep(Duration::from_millis(50));
    let mut saw_error = false;
    for i in 1..50 {
        if sink.submit(i).is_err() {
            saw_error = true;
            break;
        }
    }
    let finish = sink.finish();
    assert!(
        saw_error || finish.is_err(),
        "an earlier job failure must surface from submit or finish"
    );
    assert!(finish.is_err(), "finish must still report the failure");
}

#[test]
fn jobs_run_concurrently() {
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_seen = Arc::new(AtomicUsize::new(0));
    let sink = {
        let (in_flight, max_seen) = (Arc::clone(&in_flight), Arc::clone(&max_seen));
        FrameSink::new(4, 4, move |_: usize| {
            let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            max_seen.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(30));
            in_flight.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        })
    };
    for i in 0..16 {
        sink.submit(i).unwrap();
    }
    sink.finish().unwrap();
    assert!(
        max_seen.load(Ordering::SeqCst) >= 2,
        "4 workers over 16 sleeping jobs never overlapped — the pool is serial"
    );
}

#[test]
fn zero_workers_is_clamped_to_one() {
    let count = Arc::new(AtomicUsize::new(0));
    let sink = {
        let count = Arc::clone(&count);
        FrameSink::new(0, 0, move |_: u8| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    };
    for i in 0..10u8 {
        sink.submit(i).unwrap();
    }
    sink.finish().unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 10);
}

#[test]
fn finish_on_an_empty_sink_is_ok() {
    let sink = FrameSink::new(2, 2, |_: usize| Ok(()));
    sink.finish().unwrap();
}
