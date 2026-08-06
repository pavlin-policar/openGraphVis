//! Thread-pool scoping for the force kernels.
//!
//! The kernels express their row loops as rayon parallel iterators
//! unconditionally, and a parallel iterator runs on whichever pool is
//! installed on the calling thread. [`run_with_n_jobs`] is the only place that
//! decides how wide that pool is, so `n_jobs` is honoured exactly: a request
//! for one thread yields a one-thread pool, and nothing reaches rayon's global
//! pool, whose width is the machine's core count regardless of what the caller
//! asked for.
//!
//! Results do not depend on the pool at all. Parallelism is distributed over
//! output rows only; each row is owned by one task and its inner sums stay
//! sequential, so every `n_jobs` produces bit-identical output.

/// Run `f` inside a freshly built rayon pool of `n_jobs` threads, where 0
/// means one thread per core.
///
/// The pool is built per call and dropped on return. That keeps thread-count
/// selection a pure function of the arguments, with no global mutable state to
/// configure or contend over, and the construction cost is noise beside the
/// `O(n^2)` repulsion step it wraps.
///
/// # Panics
///
/// If the pool cannot be built, which means the OS refused to spawn its
/// threads. Falling back to the ambient pool would silently widen the
/// computation past `n_jobs`.
pub fn run_with_n_jobs<R: Send>(n_jobs: usize, f: impl FnOnce() -> R + Send) -> R {
    let mut builder = rayon::ThreadPoolBuilder::new();
    if n_jobs > 0 {
        builder = builder.num_threads(n_jobs);
    }
    let pool = builder
        .build()
        .unwrap_or_else(|e| panic!("could not build a rayon pool of {n_jobs} threads: {e}"));
    pool.install(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_has_the_requested_width() {
        for n_jobs in [1usize, 2, 4, 7] {
            let seen = run_with_n_jobs(n_jobs, rayon::current_num_threads);
            assert_eq!(seen, n_jobs, "n_jobs = {n_jobs}");
        }
    }

    #[test]
    fn zero_means_one_thread_per_core() {
        let seen = run_with_n_jobs(0, rayon::current_num_threads);
        assert_eq!(seen, std::thread::available_parallelism().unwrap().get());
    }

    #[test]
    fn a_parallel_iterator_inside_stays_within_the_pool() {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};

        // A parallel iterator picks up the installed pool, so its tasks see
        // the requested width rather than the global pool's.
        let widths: Vec<usize> = run_with_n_jobs(2, || {
            (0..64)
                .into_par_iter()
                .map(|_| rayon::current_num_threads())
                .collect()
        });
        assert!(widths.iter().all(|w| *w == 2), "{widths:?}");
    }
}
