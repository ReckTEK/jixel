/*
 * // Copyright (c) Radzivon Bartoshyk 7/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
//! Work split across lanes the host lends.
//!
//! The encoder starts no thread. A host that wants parallel encoding gives the config a [`Parallel`]: the encoder asks it to run
//! some number of lanes, and every lane takes the next free piece of the work until none is left. Without one, a single lane does
//! everything, in order. The bytes are the same either way: each piece of work is decided by its own index, never by which lane
//! runs it.
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::coder_scratch::CoderScratch;

/// Runs a count of jobs, in any order and on any threads the host chooses.
pub trait Parallel: Sync {
    /// Calls `job(i)` once for each `i` in `0..count`, and returns when all of them are done. A host that will not use
    /// threads runs them in order on the calling thread.
    fn run(&self, count: usize, job: &(dyn Fn(usize) + Sync));
}

/// Lent threads held by a config: a cheap clone the encoder keeps for one encode.
#[derive(Clone)]
pub struct SharedParallel(pub Arc<dyn Parallel + Send>);

impl std::fmt::Debug for SharedParallel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SharedParallel")
    }
}

thread_local! {
    /// Set while this thread runs a lane lent by the host: work found inside a lane runs in that lane, in order, so a host with
    /// a fixed set of threads cannot be asked to wait on itself.
    static IN_LANE: Cell<bool> = const { Cell::new(false) };
}

/// The lanes of one encode: how many there may be, who runs them, and the working storage each lane borrows.
pub(crate) struct ThreadPool {
    runner: Option<SharedParallel>,
    num_threads: usize,
    make_scratch: fn() -> CoderScratch,
    spare: Mutex<Vec<Box<CoderScratch>>>,
}

impl ThreadPool {
    pub(crate) fn new(num_threads: usize) -> Self {
        Self::new_with_scratch(num_threads, CoderScratch::default)
    }

    pub(crate) fn new_lossless(num_threads: usize) -> Self {
        Self::new_with_scratch(num_threads, CoderScratch::lossless)
    }

    fn new_with_scratch(num_threads: usize, make_scratch: fn() -> CoderScratch) -> Self {
        let num_threads = num_threads.max(1);
        #[cfg(test)]
        let runner = (num_threads > 1).then(|| SharedParallel(Arc::new(tests::ScopedThreads)));
        #[cfg(not(test))]
        let runner = None;
        Self {
            runner,
            num_threads,
            make_scratch,
            spare: Mutex::new(Vec::new()),
        }
    }

    /// Lends the threads of the host to this pool (none when `runner` is `None`).
    #[must_use]
    pub(crate) fn with_runner(mut self, runner: Option<SharedParallel>) -> Self {
        self.runner = runner;
        self
    }

    /// Lends the threads of the host to this pool in place (none when `runner` is `None`).
    pub(crate) fn set_runner(&mut self, runner: Option<SharedParallel>) {
        self.runner = runner;
    }

    #[inline]
    pub(crate) fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Whether work found now would really run on other threads.
    fn lent(&self) -> bool {
        self.num_threads > 1 && self.runner.is_some() && !IN_LANE.with(Cell::get)
    }

    fn take_scratch(&self) -> Box<CoderScratch> {
        let spare = self.spare.lock().unwrap().pop();
        spare.unwrap_or_else(|| Box::new((self.make_scratch)()))
    }

    fn give_scratch(&self, scratch: Box<CoderScratch>) {
        self.spare.lock().unwrap().push(scratch);
    }

    /// Map work that does not need worker scratch, including work borrowing
    /// entropy tables from the caller's scratch. A separate, lazy scratch lets
    /// the caller help queued jobs without aliasing those borrowed tables.
    pub(crate) fn map<T: Send>(&self, len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        if !self.lent() || len <= 1 {
            return (0..len).map(f).collect();
        }
        let mut scratch = CoderScratch::lossless();
        self.steal_map(&mut scratch, len, |i, _| f(i))
    }

    /// Visit disjoint mutable items without borrowing the caller's scratch.
    pub(crate) fn for_each_mut<T: Send>(&self, items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
        if !self.lent() || items.len() <= 1 {
            for (i, item) in items.iter_mut().enumerate() {
                f(i, item);
            }
            return;
        }
        let mut scratch = CoderScratch::lossless();
        self.steal_for_each_mut(&mut scratch, items, |i, item, _| f(i, item));
    }

    /// Run two independent jobs, allowing each to own or mutably borrow its
    /// inputs. Running jobs finish before returning or propagating a panic.
    pub(crate) fn join<A: Send, B: Send>(
        &self,
        first: impl FnOnce() -> A + Send,
        second: impl FnOnce() -> B + Send,
    ) -> (A, B) {
        let (mut first, mut second) = (Some(first), Some(second));
        let (mut a, mut b) = (None, None);
        let mut run_first = || a = Some(first.take().unwrap()());
        let mut run_second = || b = Some(second.take().unwrap()());
        let mut jobs: [&mut (dyn FnMut() + Send); 2] = [&mut run_first, &mut run_second];
        self.for_each_mut(&mut jobs, |_, run| run());
        (a.unwrap(), b.unwrap())
    }

    pub(crate) fn steal_map<T, F>(
        &self,
        caller_scratch: &mut CoderScratch,
        len: usize,
        f: F,
    ) -> Vec<T>
    where
        T: Send,
        F: Fn(usize, &mut CoderScratch) -> T + Sync,
    {
        self.steal_map_with_threads(caller_scratch, len, self.num_threads, f)
    }

    pub(crate) fn steal_map_with_threads<T, F>(
        &self,
        caller_scratch: &mut CoderScratch,
        len: usize,
        max_threads: usize,
        f: F,
    ) -> Vec<T>
    where
        T: Send,
        F: Fn(usize, &mut CoderScratch) -> T + Sync,
    {
        self.steal_map_with_threads_shared(caller_scratch, len, max_threads, &f)
    }

    fn steal_map_with_threads_shared<T>(
        &self,
        caller_scratch: &mut CoderScratch,
        len: usize,
        max_threads: usize,
        f: &(dyn Fn(usize, &mut CoderScratch) -> T + Sync),
    ) -> Vec<T>
    where
        T: Send,
    {
        let mut slots: Vec<Option<T>> = Vec::with_capacity(len);
        slots.resize_with(len, || None);
        let base = SyncPtr(slots.as_mut_ptr());
        let write = move |i: usize, scratch: &mut CoderScratch| {
            let value = f(i, scratch);
            // SAFETY: `steal_indices` hands out every index in `0..len`
            // exactly once and finishes all lanes before returning, so no
            // two writers alias and `slots` outlives every write.
            unsafe { *base.add(i) = Some(value) };
        };
        self.steal_indices(caller_scratch, len, max_threads, &write);
        slots.into_iter().map(Option::unwrap).collect()
    }

    /// Apply `f` to every item, allowing lanes to borrow distinct mutable
    /// elements without wrapping each element in a lock.
    pub(crate) fn steal_for_each_mut<T, F>(
        &self,
        caller_scratch: &mut CoderScratch,
        items: &mut [T],
        f: F,
    ) where
        T: Send,
        F: Fn(usize, &mut T, &mut CoderScratch) + Sync,
    {
        self.steal_for_each_mut_with_threads(caller_scratch, items, self.num_threads, f)
    }

    pub(crate) fn steal_for_each_mut_with_threads<T, F>(
        &self,
        caller_scratch: &mut CoderScratch,
        items: &mut [T],
        max_threads: usize,
        f: F,
    ) where
        T: Send,
        F: Fn(usize, &mut T, &mut CoderScratch) + Sync,
    {
        self.steal_for_each_mut_with_threads_shared(caller_scratch, items, max_threads, &f)
    }

    // As with maps, erase only the outer work-item callback.
    fn steal_for_each_mut_with_threads_shared<T>(
        &self,
        caller_scratch: &mut CoderScratch,
        items: &mut [T],
        max_threads: usize,
        f: &(dyn Fn(usize, &mut T, &mut CoderScratch) + Sync),
    ) where
        T: Send,
    {
        let len = items.len();
        let base = SyncPtr(items.as_mut_ptr());
        let visit = move |i: usize, scratch: &mut CoderScratch| {
            // SAFETY: every index is handed out exactly once by
            // `steal_indices`, so concurrent lanes never create overlapping
            // mutable references, and all lanes complete before this function
            // returns, keeping `items` alive.
            let item = unsafe { &mut *base.add(i) };
            f(i, item, scratch);
        };
        self.steal_indices(caller_scratch, len, max_threads, &visit);
    }

    /// Type-erased work-stealing loop shared by every map/for-each caller:
    /// hands out `0..len` once each across up to `max_threads` lanes.
    fn steal_indices(
        &self,
        caller_scratch: &mut CoderScratch,
        len: usize,
        max_threads: usize,
        f: &(dyn Fn(usize, &mut CoderScratch) + Sync),
    ) {
        let lanes = self.num_threads.min(max_threads.max(1)).min(len);
        if lanes <= 1 || !self.lent() {
            for i in 0..len {
                f(i, caller_scratch);
            }
            return;
        }
        let cursor = AtomicUsize::new(0);
        let lane = |scratch: &mut CoderScratch| loop {
            let i = cursor.fetch_add(1, Ordering::Relaxed);
            if i >= len {
                break;
            }
            f(i, scratch);
        };
        self.run_lanes(lanes, &lane);
    }

    /// Asks the host to run `lanes` lanes, each with storage of its own, and waits for all of them. A panic in a lane
    /// is held until every lane is done, then raised on the calling thread.
    fn run_lanes(&self, lanes: usize, lane: &(dyn Fn(&mut CoderScratch) + Sync)) {
        let Some(runner) = &self.runner else {
            return;
        };
        let first_panic: Mutex<Option<Box<dyn std::any::Any + Send>>> = Mutex::new(None);
        runner.0.run(lanes, &|_| {
            let outer = IN_LANE.with(|flag| flag.replace(true));
            let mut scratch = self.take_scratch();
            let result = catch_unwind(AssertUnwindSafe(|| lane(&mut scratch)));
            self.give_scratch(scratch);
            IN_LANE.with(|flag| flag.set(outer));
            if let Err(payload) = result {
                let mut slot = first_panic.lock().unwrap();
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }
        });
        if let Some(payload) = first_panic.into_inner().unwrap() {
            resume_unwind(payload);
        }
    }
}

struct SyncPtr<T>(*mut T);
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
// SAFETY: the pointer is only dereferenced at indices handed out exactly once
// by `steal_indices`, whose lanes all finish before the owner is released.
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// Method form so closures capture the whole wrapper (edition 2024
    /// captures disjoint fields, which would expose the bare pointer).
    #[inline(always)]
    fn add(self, i: usize) -> *mut T {
        // SAFETY: callers only offset within the slice/vector the pointer was taken from.
        unsafe { self.0.add(i) }
    }
}

/// Runs a closure on a thread with a 64 KiB stack and waits for it: the stack regression tests use it. (Tests are a host too.)
#[cfg(test)]
pub(crate) fn on_small_stack(f: impl FnOnce() + Send + 'static) {
    let handle = std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(f)
        .expect("start the small-stack thread");
    if let Err(payload) = handle.join() {
        resume_unwind(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::{CoderScratch, Parallel, SharedParallel, ThreadPool};
    use std::sync::Arc;

    /// A test host: every lane gets a thread of its own for the length of the call.
    pub(super) struct ScopedThreads;

    impl Parallel for ScopedThreads {
        fn run(&self, count: usize, job: &(dyn Fn(usize) + Sync)) {
            std::thread::scope(|scope| {
                for index in 1..count {
                    scope.spawn(move || job(index));
                }
                job(0);
            });
        }
    }

    #[test]
    fn nested_scratch_free_jobs_can_borrow_worker_scratch() {
        for threads in [1, 4] {
            let pool = ThreadPool::new_lossless(threads);
            let mut scratch = CoderScratch::lossless();
            let results = pool.steal_map(&mut scratch, 32, |outer, scratch| {
                scratch.alpha_tokens.clear();
                scratch
                    .alpha_tokens
                    .push(crate::entropy::Token::new(0, outer as u32));
                let tokens = &scratch.alpha_tokens;
                let (value, values) = pool.join(
                    || tokens[0].value,
                    || pool.map(17, |inner| tokens[0].value as usize * 100 + inner),
                );
                assert_eq!(value, outer as u32);
                assert_eq!(tokens[0].value, outer as u32);
                values
            });
            for (outer, values) in results.into_iter().enumerate() {
                assert_eq!(values, (0..17).map(|i| outer * 100 + i).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn the_encoder_starts_no_thread() {
        fn check_dir(dir: &std::path::Path) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    check_dir(&path);
                } else if path.extension().is_some_and(|ext| ext == "rs")
                    && path.file_name().unwrap() != "thread_pool.rs"
                {
                    let source = std::fs::read_to_string(&path).unwrap();
                    // test code may be a host (it runs lanes on threads); library code may not
                    let library = source.split("#[cfg(test)]").next().unwrap_or_default();
                    let compact: String = library.chars().filter(|c| !c.is_whitespace()).collect();
                    for forbidden in [
                        "thread::spawn",
                        "thread::scope",
                        "thread::Builder",
                        "usestd::thread::{",
                        "usestd::thread::*",
                        "available_parallelism",
                        "std::env",
                    ] {
                        assert!(
                            !compact.contains(forbidden),
                            "{} uses {forbidden}",
                            path.display()
                        );
                    }
                }
            }
        }
        check_dir(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
    }

    #[test]
    fn without_a_host_every_lane_runs_on_the_calling_thread() {
        let pool = ThreadPool::new(8).with_runner(None);
        let me = std::thread::current().id();
        let mut scratch = Box::<CoderScratch>::default();
        let ids = pool.steal_map(&mut scratch, 100, |_, _| std::thread::current().id());
        assert!(ids.into_iter().all(|id| id == me));
    }

    #[test]
    fn pool_preserves_index_order() {
        let pool = ThreadPool::new(4);
        let mut scratch = Box::<CoderScratch>::default();
        assert_eq!(
            pool.steal_map(&mut scratch, 257, |i, _scratch| i.wrapping_mul(17)),
            (0usize..257).map(|i| i.wrapping_mul(17)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn nested_maps_run_inside_their_lane() {
        let pool = ThreadPool::new(4);
        let mut scratch = Box::<CoderScratch>::default();
        let result = pool.steal_map(&mut scratch, 16, |outer, scratch| {
            pool.steal_map_with_threads(scratch, 9, 2, |inner, _scratch| outer * 100 + inner)
        });
        for (outer, row) in result.iter().enumerate() {
            assert_eq!(row, &(0..9).map(|inner| outer * 100 + inner).collect::<Vec<_>>());
        }
    }

    #[test]
    fn mutable_map_visits_each_item_once_without_locks() {
        let pool = ThreadPool::new(4);
        let mut scratch = Box::<CoderScratch>::default();
        let mut values = vec![0usize; 257];
        pool.steal_for_each_mut(&mut scratch, &mut values, |i, value, _scratch| {
            *value = i.wrapping_mul(17);
        });
        assert_eq!(
            values,
            (0usize..257).map(|i| i.wrapping_mul(17)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn lane_panic_is_propagated_and_the_pool_stays_usable() {
        let pool = ThreadPool::new(4).with_runner(Some(SharedParallel(Arc::new(ScopedThreads))));
        let mut scratch = Box::<CoderScratch>::default();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.steal_map(&mut scratch, 64, |i, _scratch| {
                assert_ne!(i, 17, "lane failure");
                i
            });
        }));
        assert!(panic.is_err());
        assert_eq!(pool.steal_map(&mut scratch, 4, |i, _scratch| i), vec![0, 1, 2, 3]);
    }
}
