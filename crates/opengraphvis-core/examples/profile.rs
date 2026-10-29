//! Per-kernel timings on a real mid-run layout.
//!
//! Reads the raw dumps written by `bench/dump_state.py` and times the tree
//! build and each force kernel separately. Python cannot separate these: the
//! repulsion terms run whether or not their coefficients are zero, so turning
//! a coefficient off measures nothing.
//!
//! Usage: `cargo run --release --example profile -- <dump-dir> [n_jobs] [reps]`

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use opengraphvis_core::bh::repulsion_bh;
use opengraphvis_core::forces::{attraction_csr, gravity, repulsion_exact};
use opengraphvis_core::laws::{DissuadeHubs, Fa2Linear, InverseSquareMass};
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

fn read_i32(path: &Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

/// Best-of-`reps` wall clock, in milliseconds.
fn best_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    f(); // warm up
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
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(7);

    let flat = read_f32(&dir.join("pos.f32"));
    let mass = read_f32(&dir.join("mass.f32"));
    let indptr = read_i32(&dir.join("indptr.i32"));
    let indices = read_i32(&dir.join("indices.i32"));
    let data = read_f32(&dir.join("data.f32"));

    let (pos, tail) = flat.as_chunks::<2>();
    assert!(tail.is_empty(), "position dump is not 2-dimensional");
    let n = pos.len();
    assert_eq!(mass.len(), n, "mass dump disagrees about the node count");

    let mean_mass = mass.iter().fold(0.0f32, |a, &b| a + b) / n as f32;
    let mut out = vec![[0.0f32; 2]; n];

    run_with_n_jobs(n_jobs, || {
        let build_ms = best_ms(reps, || {
            std::hint::black_box(BhTree::build(pos, &mass));
        });

        let tree = BhTree::build(pos, &mass);
        let n_nodes = tree.nodes.len();
        let bytes = n_nodes * std::mem::size_of_val(&tree.nodes[0]);

        let bh_ms = best_ms(reps, || {
            out.iter_mut().for_each(|r| *r = [0.0; 2]);
            repulsion_bh(
                &tree,
                pos,
                &mass,
                InverseSquareMass { scaling_ratio: 2.0 },
                0.5,
                &mut out,
            );
        });

        let attr_ms = best_ms(reps, || {
            out.iter_mut().for_each(|r| *r = [0.0; 2]);
            attraction_csr(
                &indptr,
                &indices,
                &data,
                pos,
                &mass,
                mean_mass,
                Fa2Linear(DissuadeHubs(false)),
                &mut out,
            );
        });

        let grav_ms = best_ms(reps, || {
            out.iter_mut().for_each(|r| *r = [0.0; 2]);
            gravity(pos, &mass, 2.0, 1.0, false, &mut out);
        });

        let zero_ms = best_ms(reps, || {
            out.iter_mut().for_each(|r| *r = [0.0; 2]);
        });

        // Exact repulsion at this n would take minutes; time a prefix and
        // report the rate rather than extrapolating a total.
        let small = 4000.min(n);
        let mut small_out = vec![[0.0f32; 2]; small];
        let exact_ms = best_ms(reps, || {
            small_out.iter_mut().for_each(|r| *r = [0.0; 2]);
            repulsion_exact(
                &pos[..small],
                &mass[..small],
                InverseSquareMass { scaling_ratio: 2.0 },
                &mut small_out,
            );
        });

        println!("{{");
        println!("  \"n\": {n},");
        println!("  \"n_jobs\": {n_jobs},");
        println!("  \"reps\": {reps},");
        println!("  \"tree_nodes\": {n_nodes},");
        println!("  \"tree_bytes\": {bytes},");
        println!("  \"tree_build_ms\": {build_ms:.3},");
        println!("  \"bh_traverse_ms\": {bh_ms:.3},");
        println!("  \"attraction_ms\": {attr_ms:.3},");
        println!("  \"gravity_ms\": {grav_ms:.3},");
        println!("  \"zero_out_ms\": {zero_ms:.3},");
        println!("  \"exact_prefix_n\": {small},");
        println!("  \"exact_prefix_ms\": {exact_ms:.3}");
        println!("}}");
    });
}
