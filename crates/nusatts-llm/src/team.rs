//! Threads that work on one thing together. Between the steps of an answer they wait awake, since a step takes microseconds; between answers
//! they sleep.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    job: UnsafeCell<Option<Job>>,
    count: AtomicUsize,
    /// The next piece to take.
    next: AtomicUsize,
    /// Goes up with each step.
    step: AtomicUsize,
    /// Helpers that have not finished the step.
    busy: AtomicUsize,
    awake: AtomicBool,
    end: AtomicBool,
    door: (Mutex<()>, Condvar),
}

// SAFETY: `job` is written only by `Team::each` while every helper waits for the next step, and read only during that step.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Team {
    shared: Arc<Shared>,
    helpers: Vec<std::thread::JoinHandle<()>>,
}

fn pause(turns: &mut u32) {
    *turns += 1;
    if *turns < 4000 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now(); // more threads than free cores: let the others go on
    }
}

impl Shared {
    fn work(&self, f: &(dyn Fn(usize) + Sync)) {
        let n = self.count.load(Relaxed);
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
    }

    fn help(&self) {
        let mut seen = 0;
        loop {
            let mut turns = 0;
            while self.step.load(Acquire) == seen {
                if self.end.load(Relaxed) {
                    return;
                }
                if self.awake.load(Relaxed) {
                    pause(&mut turns);
                } else {
                    let mut g = self.door.0.lock().unwrap();
                    while !self.awake.load(Relaxed) && !self.end.load(Relaxed) && self.step.load(Acquire) == seen {
                        g = self.door.1.wait(g).unwrap();
                    }
                }
            }
            seen += 1;
            // SAFETY: `each` set the job before this step and does not return before `busy` is zero.
            if let Some(f) = unsafe { *self.job.get() } {
                // a helper that died would leave everyone waiting
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.work(unsafe { &*f }))).is_err() {
                    std::process::abort();
                }
            }
            self.busy.fetch_sub(1, Release);
        }
    }
}

impl Team {
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(None),
            count: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            step: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            awake: AtomicBool::new(false),
            end: AtomicBool::new(false),
            door: (Mutex::new(()), Condvar::new()),
        });
        let helpers = (1..threads.max(1)).map(|_| {
            let s = shared.clone();
            std::thread::spawn(move || s.help())
        });
        Self { helpers: helpers.collect(), shared }
    }

    pub fn size(&self) -> usize {
        self.helpers.len() + 1
    }

    fn set_awake(&self, on: bool) {
        let _g = self.shared.door.0.lock().unwrap();
        self.shared.awake.store(on, Relaxed);
        self.shared.door.1.notify_all();
    }

    pub fn wake(&mut self) {
        self.set_awake(true);
    }

    pub fn rest(&mut self) {
        self.set_awake(false);
    }

    /// Runs `f(0)`, `f(1)` ... `f(n - 1)`, each once, on all threads, and waits for them.
    pub fn each(&mut self, n: usize, f: impl Fn(usize) + Sync) {
        if self.helpers.is_empty() || n < 2 {
            return (0..n).for_each(f);
        }
        let s = &*self.shared;
        let f: &(dyn Fn(usize) + Sync) = &f;
        // SAFETY: the helpers wait for the next step (`busy` is zero), and the borrow is over only after they have finished it.
        unsafe { *s.job.get() = Some(std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(f)) };
        s.count.store(n, Relaxed);
        s.next.store(0, Relaxed);
        s.busy.store(self.helpers.len(), Relaxed);
        s.step.fetch_add(1, Release);
        if !s.awake.load(Relaxed) {
            let _g = s.door.0.lock().unwrap();
            s.door.1.notify_all();
        }
        let _wait = Wait(s); // also when f panics here
        s.work(f);
    }
}

struct Wait<'a>(&'a Shared);

impl Drop for Wait<'_> {
    fn drop(&mut self) {
        let mut turns = 0;
        while self.0.busy.load(Acquire) != 0 {
            pause(&mut turns);
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.end.store(true, Relaxed);
        self.set_awake(false);
        for h in self.helpers.drain(..) {
            let _ = h.join();
        }
    }
}

/// A slice of which each thread writes another part.
pub struct Parts<T>(*mut T, usize);

// SAFETY: see `part`.
unsafe impl<T: Send> Sync for Parts<T> {}
unsafe impl<T: Send> Send for Parts<T> {}

impl<T> Parts<T> {
    pub fn new(x: &mut [T]) -> Self {
        Self(x.as_mut_ptr(), x.len())
    }

    /// # Safety
    /// No two parts in use at the same time may overlap, and the slice must outlive them.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, from: usize, n: usize) -> &mut [T] {
        assert!(from + n <= self.1);
        std::slice::from_raw_parts_mut(self.0.add(from), n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn does_each_piece_once() {
        for threads in [1, 3] {
            let mut t = Team::new(threads);
            for round in 0..300 {
                if round % 50 == 0 {
                    t.wake();
                } else if round % 50 == 30 {
                    t.rest();
                }
                let done: Vec<AtomicUsize> = (0..round % 17).map(|_| AtomicUsize::new(0)).collect();
                t.each(done.len(), |i| {
                    done[i].fetch_add(1, Relaxed);
                });
                assert!(done.iter().all(|d| d.load(Relaxed) == 1));
            }
        }
    }
}
