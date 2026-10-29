//! Where the tree build's time goes.
//!
//! The build is sequential and is the Amdahl ceiling on a many-thread
//! iteration, so it needs a breakdown before it is worth changing. The Morton
//! key pass and the radix sort are timed directly through their public
//! entry points; whatever is left of `BhTree::build` is the bounding box and
//! the arena construction.
//!
//! Usage: `cargo run --release --example treebuild -- <dump-dir> [n_jobs] [reps]`

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use opengraphvis_core::morton;
use opengraphvis_core::parallel::run_with_n_jobs;
use opengraphvis_core::tree::BhTree;

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn best_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dir = Path::new(args.get(1).map(String::as_str).unwrap_or("bench/state"));
    let n_jobs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(9);

    let flat = read_f32(&dir.join("pos.f32"));
    let mass = read_f32(&dir.join("mass.f32"));
    let (pos, tail) = flat.as_chunks::<2>();
    assert!(tail.is_empty(), "position dump is not 2-dimensional");
    let n = pos.len();

    // The cube the tree subdivides, recomputed here so the key pass can be
    // timed on its own against exactly the input the build gives it.
    let mut lo = pos[0];
    let mut hi = pos[0];
    for p in &pos[1..] {
        for d in 0..2 {
            if p[d] < lo[d] {
                lo[d] = p[d];
            }
            if p[d] > hi[d] {
                hi[d] = p[d];
            }
        }
    }
    let mut extent = 0.0f32;
    let mut center = [0.0f32; 2];
    for d in 0..2 {
        center[d] = (lo[d] + hi[d]) * 0.5;
        extent = extent.max(hi[d] - lo[d]);
    }
    let cube_lo = [center[0] - extent * 0.5, center[1] - extent * 0.5];

    run_with_n_jobs(n_jobs, || {
        let keys_ms = best_ms(reps, || {
            std::hint::black_box(morton::keys_in_cube(flat.as_slice(), 2, &cube_lo, extent));
        });
        let keys = morton::keys_in_cube(flat.as_slice(), 2, &cube_lo, extent);
        let sort_ms = best_ms(reps, || {
            std::hint::black_box(morton::order_by_key(&keys));
        });
        let total_ms = best_ms(reps, || {
            std::hint::black_box(BhTree::build(pos, &mass));
        });
        let tree = BhTree::build(pos, &mass);

        println!(
            "{{\n  \"n\": {},\n  \"n_jobs\": {},\n  \"nodes\": {},\n  \
             \"keys_ms\": {:.3},\n  \"sort_ms\": {:.3},\n  \
             \"rest_ms\": {:.3},\n  \"total_ms\": {:.3}\n}}",
            n,
            n_jobs,
            tree.nodes.len(),
            keys_ms,
            sort_ms,
            total_ms - keys_ms - sort_ms,
            total_ms,
        );
    });
}
