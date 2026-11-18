//! The worker count must not perturb a single bit of the result.
//!
//! Parallelism is distributed over output rows only, and each row's inner sums
//! stay sequential, so the arithmetic a given row performs is the same
//! whatever pool it lands in. These tests pin that down against the frozen
//! rounding of the NumPy reference: anything weaker than bitwise equality —
//! a parallel reduce, a chunked partial sum — would show up here as a
//! differing low bit.

use opengraphvis_core::{update, update_dyn, Adjacency, Fa2Model, ForceModel, ForceParams};

/// Deterministic xorshift64*, so the fixture does not depend on an RNG crate.
struct Xorshift(u64);

impl Xorshift {
    fn new(seed: u64) -> Self {
        Xorshift(seed | 1)
    }

    /// Uniform draw from [-1, 1).
    fn uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let u = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64;
        2.0 * u - 1.0
    }
}

/// A weighted cloud with a sparse-enough adjacency that the CSR rows differ in
/// length.
struct Cloud {
    n: usize,
    dim: usize,
    pos: Vec<f64>,
    mass: Vec<f64>,
    dense: Vec<f64>,
    indptr: Vec<i32>,
    indices: Vec<i32>,
    data: Vec<f64>,
}

impl Cloud {
    fn new(n: usize, dim: usize, seed: u64) -> Self {
        let mut rng = Xorshift::new(seed);
        let pos: Vec<f64> = (0..n * dim).map(|_| rng.uniform() * 40.0).collect();
        // uniform() spans [-1, 1), so masses land in [0.5, 4).
        let mass: Vec<f64> = (0..n).map(|_| 2.25 + 1.75 * rng.uniform()).collect();

        let mut dense = vec![0.0f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.uniform() < 0.9 {
                    continue;
                }
                let w = 5.05 + 4.95 * rng.uniform();
                dense[i * n + j] = w;
                dense[j * n + i] = w;
            }
        }

        let mut indptr = vec![0i32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let w = dense[i * n + j];
                if w != 0.0 {
                    indices.push(j as i32);
                    data.push(w);
                }
            }
            indptr.push(indices.len() as i32);
        }

        Self {
            n,
            dim,
            pos,
            mass,
            dense,
            indptr,
            indices,
            data,
        }
    }

    fn adjacency(&self, layout: Layout) -> Adjacency<'_, f64, i32> {
        match layout {
            Layout::Dense => Adjacency::Dense(&self.dense),
            Layout::Csr => Adjacency::Csr {
                indptr: &self.indptr,
                indices: &self.indices,
                data: &self.data,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    Dense,
    Csr,
}

fn params(use_bh: bool, n_jobs: usize) -> ForceParams<f64> {
    ForceParams {
        model: ForceModel::ForceAtlas2(Fa2Model {
            scaling_ratio: 2.5,
            dissuade_hubs: true,
            gravity: 0.75,
            strong_gravity: false,
            lin_log: true,
        }),
        use_bh,
        theta: 0.5,
        n_jobs,
        sampling: None,
    }
}

fn assert_bit_equal(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{what}: element {i}: got {g}, want {w}"
        );
    }
}

/// Worker counts compared against the single-threaded baseline. 0 asks for
/// every core, and 4 asks for a width the machine may or may not have.
const WORKER_COUNTS: [usize; 2] = [4, 0];

/// Each count is run three times: a single agreeing run could hide a
/// scheduling order that only occasionally differs.
const REPEATS: usize = 3;

/// The const-D path, exercised at D = 2 over `&[[f64; 2]]` rows.
fn const_path_agrees(layout: Layout, use_bh: bool) {
    let cloud = Cloud::new(300, 2, 0x0d37_0002);
    let rows: Vec<[f64; 2]> = cloud.pos.as_chunks::<2>().0.to_vec();

    let mut want = vec![[0.0f64; 2]; cloud.n];
    update::<f64, i32, 2>(
        cloud.adjacency(layout),
        &rows,
        &cloud.mass,
        &params(use_bh, 1),
        &mut want,
    )
    .unwrap();
    let want_flat: Vec<f64> = want.iter().flatten().copied().collect();

    for n_jobs in WORKER_COUNTS {
        for repeat in 0..REPEATS {
            let mut got = vec![[0.0f64; 2]; cloud.n];
            update::<f64, i32, 2>(
                cloud.adjacency(layout),
                &rows,
                &cloud.mass,
                &params(use_bh, n_jobs),
                &mut got,
            )
            .unwrap();
            let got_flat: Vec<f64> = got.iter().flatten().copied().collect();
            assert_bit_equal(
                &got_flat,
                &want_flat,
                &format!("const D=2 {layout:?} use_bh={use_bh} n_jobs={n_jobs} repeat={repeat}"),
            );
        }
    }
}

/// The dynamic path, exercised at dim = 5 over a flat slice.
fn dyn_path_agrees(layout: Layout, use_bh: bool) {
    let cloud = Cloud::new(300, 5, 0x0d37_0005);

    let mut want = vec![0.0f64; cloud.n * cloud.dim];
    update_dyn::<f64, i32>(
        cloud.adjacency(layout),
        &cloud.pos,
        cloud.dim,
        &cloud.mass,
        &params(use_bh, 1),
        &mut want,
    )
    .unwrap();

    for n_jobs in WORKER_COUNTS {
        for repeat in 0..REPEATS {
            let mut got = vec![0.0f64; cloud.n * cloud.dim];
            update_dyn::<f64, i32>(
                cloud.adjacency(layout),
                &cloud.pos,
                cloud.dim,
                &cloud.mass,
                &params(use_bh, n_jobs),
                &mut got,
            )
            .unwrap();
            assert_bit_equal(
                &got,
                &want,
                &format!("dyn dim=5 {layout:?} use_bh={use_bh} n_jobs={n_jobs} repeat={repeat}"),
            );
        }
    }
}

#[test]
fn const_path_exact_repulsion_is_worker_count_independent() {
    const_path_agrees(Layout::Dense, false);
    const_path_agrees(Layout::Csr, false);
}

#[test]
fn const_path_barnes_hut_is_worker_count_independent() {
    const_path_agrees(Layout::Dense, true);
    const_path_agrees(Layout::Csr, true);
}

#[test]
fn dyn_path_exact_repulsion_is_worker_count_independent() {
    dyn_path_agrees(Layout::Dense, false);
    dyn_path_agrees(Layout::Csr, false);
}

#[test]
fn dyn_path_barnes_hut_is_worker_count_independent() {
    dyn_path_agrees(Layout::Dense, true);
    dyn_path_agrees(Layout::Csr, true);
}

/// A fixture that leaves every row at zero would pass the comparisons above
/// without exercising anything.
#[test]
fn the_fixture_produces_a_non_trivial_field() {
    let cloud = Cloud::new(300, 5, 0x0d37_0005);
    let mut out = vec![0.0f64; cloud.n * cloud.dim];
    update_dyn::<f64, i32>(
        cloud.adjacency(Layout::Csr),
        &cloud.pos,
        cloud.dim,
        &cloud.mass,
        &params(false, 1),
        &mut out,
    )
    .unwrap();

    assert!(out.iter().all(|v| v.is_finite()));
    assert!(out.iter().filter(|v| **v != 0.0).count() > out.len() / 2);
    assert!(cloud.indices.len() > cloud.n, "the graph has too few edges");
}
