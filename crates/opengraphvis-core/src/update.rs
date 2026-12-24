use std::fmt;

use crate::bh::repulsion_bh;
use crate::block_sum::BlockSum;
use crate::forces::{attraction_csr, attraction_dense, gravity, repulsion_exact};
use crate::forces::{
    attraction_csr_dyn, attraction_dense_dyn, gravity_dyn, repulsion_bh_dyn, repulsion_exact_dyn,
};
use crate::laws::{
    DissuadeHubs, EdgeLaw, Fa2LinLog, Fa2Linear, InverseSquare, InverseSquareMass, PairLaw,
    PowerAttraction, PowerRepulsion, RepulsionLaw, SpringAttraction, TAttraction, TRepulsion,
};
use crate::parallel::run_with_n_jobs;
use crate::params::{
    Fa2Model, ForceModel, ForceParams, NoackModel, SamplerKind, Sampling, SpringModel, TFdpModel,
    MAX_SAMPLING_DIM,
};
use crate::sampling::{budgets, mass_prefix, projection_order, repulsion_sampled, Plan};
use crate::scalar::{Idx, Scalar};
use crate::tree::BhTree;
use crate::tree_dyn::{BhTreeDyn, MAX_BH_DIM};

/// Edge weights, either as a scipy-style CSR triple or a row-major dense
/// `n x n` block. Both must be symmetric.
#[derive(Clone, Copy)]
pub enum Adjacency<'a, T, I> {
    Csr {
        indptr: &'a [I],
        indices: &'a [I],
        data: &'a [T],
    },
    Dense(&'a [T]),
}

#[derive(Debug)]
pub enum LayoutError {
    /// Only dimensions with a monomorphised kernel can be dispatched.
    UnsupportedDim(usize),
    /// A Barnes-Hut cell splits into up to `2^dim` children, so the tree is
    /// capped at [`MAX_BH_DIM`]; exact repulsion has no such limit.
    BhDimTooLarge { dim: usize, max: usize },
    /// A flat coordinate slice is not a whole number of rows.
    RaggedRows {
        what: &'static str,
        len: usize,
        dim: usize,
    },
    /// Two inputs disagree about the graph size.
    LengthMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// The model's repulsion does not summarise over tree cells.
    NoBarnesHut(&'static str),
    /// A sampled repulsion and a Barnes-Hut one were both asked for.
    SamplingWithBarnesHut,
    /// A projection direction is stored inline and has a fixed capacity.
    ProjectionDimTooLarge { dim: usize, max: usize },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutError::UnsupportedDim(dim) => write!(f, "unsupported dimension {dim}"),
            LayoutError::BhDimTooLarge { dim, max } => write!(
                f,
                "Barnes-Hut splits a cell into up to 2^dim children and is capped at dimension {max}; \
                 dimension {dim} requires exact repulsion"
            ),
            LayoutError::RaggedRows { what, len, dim } => {
                write!(f, "{what} of length {len} is not a multiple of dim {dim}")
            }
            LayoutError::LengthMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what} has length {got}, expected {expected}"),
            LayoutError::NoBarnesHut(model) => write!(
                f,
                "the {model} repulsion has no Barnes-Hut form; use exact or sampled repulsion"
            ),
            LayoutError::SamplingWithBarnesHut => write!(
                f,
                "a sampled repulsion replaces the Barnes-Hut one; ask for one or the other"
            ),
            LayoutError::ProjectionDimTooLarge { dim, max } => write!(
                f,
                "projection sampling supports up to {max} dimensions, not {dim}"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

fn check_len(what: &'static str, got: usize, expected: usize) -> Result<(), LayoutError> {
    if got == expected {
        Ok(())
    } else {
        Err(LayoutError::LengthMismatch {
            what,
            expected,
            got,
        })
    }
}

fn mean_mass<T: Scalar>(mass: &[T]) -> T {
    let mut sum = T::zero();
    for m in mass {
        sum += *m;
    }
    sum / T::from_usize(mass.len()).unwrap()
}

/// Attraction over the adjacency, added into `out`.
fn attract<T, I, A, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    mean: T,
    edge: A,
    out: &mut [[T; D]],
) -> Result<(), LayoutError>
where
    T: Scalar,
    I: Idx,
    A: EdgeLaw<T>,
{
    let n = pos.len();

    match adj {
        Adjacency::Csr {
            indptr,
            indices,
            data,
        } => {
            check_len("indptr", indptr.len(), n + 1)?;
            check_len("data", data.len(), indices.len())?;
            attraction_csr(indptr, indices, data, pos, mass, mean, edge, out);
        }
        Adjacency::Dense(dense) => {
            check_len("adjacency", dense.len(), n * n)?;
            attraction_dense(dense, pos, mass, mean, edge, out);
        }
    }
    Ok(())
}

/// The sampled repulsion, subtracted from `out`, over flat row-major slices.
///
/// Shared by both dimension paths, which is what makes them bit-equal here.
/// The budget comes from the stored edges of each row, so `adj` is read for
/// its structure alone.
fn repel_sampled<T, I, R>(
    adj: Adjacency<'_, T, I>,
    pos: &[T],
    dim: usize,
    mass: &[T],
    law: R,
    sampling: &Sampling,
    out: &mut [T],
) -> Result<(), LayoutError>
where
    T: Scalar,
    I: Idx,
    R: PairLaw<T>,
{
    let n = mass.len();
    let k = sampling.negatives_per_edge;
    let budget = match adj {
        Adjacency::Csr { indptr, .. } => {
            check_len("indptr", indptr.len(), n + 1)?;
            let nnz = indptr[n].as_usize() - indptr[0].as_usize();
            budgets(
                (0..n).map(|i| indptr[i + 1].as_usize() - indptr[i].as_usize()),
                n,
                nnz,
                k,
            )
        }
        Adjacency::Dense(dense) => {
            check_len("adjacency", dense.len(), n * n)?;
            let rows: Vec<usize> = dense
                .chunks(n.max(1))
                .map(|row| row.iter().filter(|w| **w != T::zero()).count())
                .collect();
            let nnz = rows.iter().sum();
            budgets(rows.into_iter(), n, nnz, k)
        }
    };

    match sampling.kind {
        SamplerKind::Uniform => {
            let (prefix, total) = mass_prefix(mass);
            let plan = Plan::Uniform {
                seed: sampling.seed,
                iteration: sampling.iteration,
                prefix: &prefix,
                total,
            };
            repulsion_sampled(pos, dim, mass, &budget, plan, law, out);
        }
        SamplerKind::Projection {
            range,
            scale,
            direction,
        } => {
            if dim > MAX_SAMPLING_DIM {
                return Err(LayoutError::ProjectionDimTooLarge {
                    dim,
                    max: MAX_SAMPLING_DIM,
                });
            }
            let (order, rank) = projection_order(pos, dim, &direction[..dim]);
            let plan = Plan::Projection {
                seed: sampling.seed,
                iteration: sampling.iteration,
                order: &order,
                rank: &rank,
                range,
                scale,
            };
            repulsion_sampled(pos, dim, mass, &budget, plan, law, out);
        }
    }
    Ok(())
}

/// The repulsion of a law that is only defined pair by pair: sampled when
/// sampling is asked for, exact otherwise.
fn repel_pairwise<T, I, R, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    law: R,
    params: &ForceParams<T>,
    out: &mut [[T; D]],
) -> Result<(), LayoutError>
where
    T: Scalar,
    I: Idx,
    R: PairLaw<T>,
{
    match &params.sampling {
        Some(sampling) => repel_sampled(
            adj,
            pos.as_flattened(),
            D,
            mass,
            law,
            sampling,
            out.as_flattened_mut(),
        ),
        None => {
            repulsion_exact(pos, mass, law, out);
            Ok(())
        }
    }
}

/// Attraction over the adjacency followed by repulsion over every pair, both
/// under laws chosen by the caller.
///
/// Every model in the crate is this pair plus at most a per-node term applied
/// afterwards, so the sequencing, the choice of repulsion and the length
/// checks live here once rather than once per model.
#[allow(clippy::too_many_arguments)]
fn attract_and_repel<T, I, A, R, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    mean: T,
    edge: A,
    repulsion: R,
    params: &ForceParams<T>,
    out: &mut [[T; D]],
) -> Result<(), LayoutError>
where
    T: Scalar + BlockSum,
    I: Idx,
    A: EdgeLaw<T>,
    R: RepulsionLaw<T>,
{
    attract(adj, pos, mass, mean, edge, out)?;

    if params.use_bh {
        let tree = BhTree::build(pos, mass);
        repulsion_bh(&tree, pos, mass, repulsion, params.theta, out);
        Ok(())
    } else {
        repel_pairwise(adj, pos, mass, repulsion, params, out)
    }
}

/// ForceAtlas2: attraction, repulsion, then gravity, in that order.
fn update_fa2<T: Scalar + BlockSum, I: Idx, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    model: &Fa2Model<T>,
    params: &ForceParams<T>,
    out: &mut [[T; D]],
) -> Result<(), LayoutError> {
    let mean = mean_mass(mass);
    let hubs = DissuadeHubs(model.dissuade_hubs);
    let repulsion = InverseSquareMass {
        scaling_ratio: model.scaling_ratio,
    };

    // Lin-log is a different law rather than a flag inside one, so the two
    // are separate instantiations and the linear kernel never tests for it.
    if model.lin_log {
        attract_and_repel(
            adj,
            pos,
            mass,
            mean,
            Fa2LinLog(hubs),
            repulsion,
            params,
            out,
        )?;
    } else {
        attract_and_repel(
            adj,
            pos,
            mass,
            mean,
            Fa2Linear(hubs),
            repulsion,
            params,
            out,
        )?;
    }

    gravity(
        pos,
        mass,
        model.scaling_ratio,
        model.gravity,
        model.strong_gravity,
        out,
    );
    Ok(())
}

/// Spring-electrical: attraction and repulsion, and nothing else.
fn update_spring<T: Scalar + BlockSum, I: Idx, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    model: &SpringModel<T>,
    params: &ForceParams<T>,
    out: &mut [[T; D]],
) -> Result<(), LayoutError> {
    attract_and_repel(
        adj,
        pos,
        mass,
        mean_mass(mass),
        SpringAttraction { k: model.k },
        InverseSquare {
            strength: model.repulsion_strength,
        },
        params,
        out,
    )
}

/// Noack: matching power laws, and nothing else -- the model defines no
/// gravity, so a layout under it is recentred rather than pulled anywhere.
fn update_noack<T: Scalar + BlockSum, I: Idx, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    model: &NoackModel<T>,
    params: &ForceParams<T>,
    out: &mut [[T; D]],
) -> Result<(), LayoutError> {
    attract_and_repel(
        adj,
        pos,
        mass,
        mean_mass(mass),
        PowerAttraction::with_floor(model.a, model.dist_floor),
        PowerRepulsion::with_floor(model.repulsion_strength, model.r, model.dist_floor),
        params,
        out,
    )
}

/// t-FDP: the t-force attraction and its additively weighted repulsion. The
/// repulsion has no Barnes-Hut form, so only exact and sampled repulsion
/// are offered.
fn update_tfdp<T: Scalar + BlockSum, I: Idx, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    model: &TFdpModel<T>,
    params: &ForceParams<T>,
    out: &mut [[T; D]],
) -> Result<(), LayoutError> {
    let edge = TAttraction {
        alpha: model.alpha,
        beta: model.beta,
    };
    attract(adj, pos, mass, mean_mass(mass), edge, out)?;
    let repulsion = TRepulsion {
        strength: model.repulsion_strength,
    };
    repel_pairwise(adj, pos, mass, repulsion, params, out)
}

/// The combinations of repulsion settings no kernel serves.
fn check_repulsion<T: Scalar>(params: &ForceParams<T>) -> Result<(), LayoutError> {
    if params.use_bh && params.sampling.is_some() {
        return Err(LayoutError::SamplingWithBarnesHut);
    }
    if params.use_bh && matches!(params.model, ForceModel::TFdp(_)) {
        return Err(LayoutError::NoBarnesHut("t-FDP"));
    }
    Ok(())
}

/// Single update step: zeroes `out`, then applies the model's forces.
///
/// The kernels run inside a pool of `params.n_jobs` threads. The accumulation
/// order fixes the rounding of the result and is part of the contract with the
/// NumPy reference; it is independent of the thread count.
pub fn update<T: Scalar + BlockSum, I: Idx, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[[T; D]],
    mass: &[T],
    params: &ForceParams<T>,
    out: &mut [[T; D]],
) -> Result<(), LayoutError> {
    let n = pos.len();
    check_len("mass", mass.len(), n)?;
    check_len("out", out.len(), n)?;
    check_repulsion(params)?;

    run_with_n_jobs(params.n_jobs, move || {
        for row in out.iter_mut() {
            *row = [T::zero(); D];
        }

        match &params.model {
            ForceModel::ForceAtlas2(m) => update_fa2(adj, pos, mass, m, params, out),
            ForceModel::SpringElectrical(m) => update_spring(adj, pos, mass, m, params, out),
            ForceModel::Noack(m) => update_noack(adj, pos, mass, m, params, out),
            ForceModel::TFdp(m) => update_tfdp(adj, pos, mass, m, params, out),
        }
    })
}

fn update_flat<T: Scalar + BlockSum, I: Idx, const D: usize>(
    adj: Adjacency<'_, T, I>,
    pos: &[T],
    mass: &[T],
    params: &ForceParams<T>,
    out: &mut [T],
) -> Result<(), LayoutError> {
    let (pos_rows, pos_tail) = pos.as_chunks::<D>();
    if !pos_tail.is_empty() {
        return Err(LayoutError::RaggedRows {
            what: "pos",
            len: pos.len(),
            dim: D,
        });
    }
    let out_len = out.len();
    let (out_rows, out_tail) = out.as_chunks_mut::<D>();
    if !out_tail.is_empty() {
        return Err(LayoutError::RaggedRows {
            what: "out",
            len: out_len,
            dim: D,
        });
    }

    update::<T, I, D>(adj, pos_rows, mass, params, out_rows)
}

/// Single update step for a dimension known only at runtime.
///
/// The twin of [`update`] over flat row-major `(n * dim,)` slices, applying
/// the same kernels in the same order and under the same `params.n_jobs`
/// thread pool. Exact repulsion accepts any `dim >= 1`; Barnes-Hut is capped
/// at [`MAX_BH_DIM`].
pub fn update_dyn<T: Scalar + BlockSum, I: Idx>(
    adj: Adjacency<'_, T, I>,
    pos: &[T],
    dim: usize,
    mass: &[T],
    params: &ForceParams<T>,
    out: &mut [T],
) -> Result<(), LayoutError> {
    if dim == 0 {
        return Err(LayoutError::UnsupportedDim(0));
    }
    if !pos.len().is_multiple_of(dim) {
        return Err(LayoutError::RaggedRows {
            what: "pos",
            len: pos.len(),
            dim,
        });
    }
    if !out.len().is_multiple_of(dim) {
        return Err(LayoutError::RaggedRows {
            what: "out",
            len: out.len(),
            dim,
        });
    }

    let n = pos.len() / dim;
    check_len("mass", mass.len(), n)?;
    check_len("out", out.len() / dim, n)?;
    if params.use_bh && dim > MAX_BH_DIM {
        return Err(LayoutError::BhDimTooLarge {
            dim,
            max: MAX_BH_DIM,
        });
    }
    check_repulsion(params)?;

    run_with_n_jobs(params.n_jobs, move || {
        for v in out.iter_mut() {
            *v = T::zero();
        }

        match &params.model {
            ForceModel::ForceAtlas2(m) => {
                let hubs = DissuadeHubs(m.dissuade_hubs);
                let repulsion = InverseSquareMass {
                    scaling_ratio: m.scaling_ratio,
                };
                if m.lin_log {
                    attract_and_repel_dyn(
                        adj,
                        pos,
                        dim,
                        mass,
                        Fa2LinLog(hubs),
                        repulsion,
                        params,
                        out,
                    )?;
                } else {
                    attract_and_repel_dyn(
                        adj,
                        pos,
                        dim,
                        mass,
                        Fa2Linear(hubs),
                        repulsion,
                        params,
                        out,
                    )?;
                }
                gravity_dyn(
                    pos,
                    dim,
                    mass,
                    m.scaling_ratio,
                    m.gravity,
                    m.strong_gravity,
                    out,
                );
                Ok(())
            }
            ForceModel::SpringElectrical(m) => attract_and_repel_dyn(
                adj,
                pos,
                dim,
                mass,
                SpringAttraction { k: m.k },
                InverseSquare {
                    strength: m.repulsion_strength,
                },
                params,
                out,
            ),
            ForceModel::Noack(m) => attract_and_repel_dyn(
                adj,
                pos,
                dim,
                mass,
                PowerAttraction::with_floor(m.a, m.dist_floor),
                PowerRepulsion::with_floor(m.repulsion_strength, m.r, m.dist_floor),
                params,
                out,
            ),
            ForceModel::TFdp(m) => {
                let edge = TAttraction {
                    alpha: m.alpha,
                    beta: m.beta,
                };
                attract_dyn(adj, pos, dim, mass, edge, out)?;
                let repulsion = TRepulsion {
                    strength: m.repulsion_strength,
                };
                repel_pairwise_dyn(adj, pos, dim, mass, repulsion, params, out)
            }
        }
    })
}

/// The runtime-dimension twin of [`attract`].
fn attract_dyn<T, I, A>(
    adj: Adjacency<'_, T, I>,
    pos: &[T],
    dim: usize,
    mass: &[T],
    edge: A,
    out: &mut [T],
) -> Result<(), LayoutError>
where
    T: Scalar,
    I: Idx,
    A: EdgeLaw<T>,
{
    let n = mass.len();
    let mean = mean_mass(mass);

    match adj {
        Adjacency::Csr {
            indptr,
            indices,
            data,
        } => {
            check_len("indptr", indptr.len(), n + 1)?;
            check_len("data", data.len(), indices.len())?;
            attraction_csr_dyn(indptr, indices, data, pos, dim, mass, mean, edge, out);
        }
        Adjacency::Dense(dense) => {
            check_len("adjacency", dense.len(), n * n)?;
            attraction_dense_dyn(dense, pos, dim, mass, mean, edge, out);
        }
    }
    Ok(())
}

/// The runtime-dimension twin of [`repel_pairwise`].
fn repel_pairwise_dyn<T, I, R>(
    adj: Adjacency<'_, T, I>,
    pos: &[T],
    dim: usize,
    mass: &[T],
    law: R,
    params: &ForceParams<T>,
    out: &mut [T],
) -> Result<(), LayoutError>
where
    T: Scalar,
    I: Idx,
    R: PairLaw<T>,
{
    match &params.sampling {
        Some(sampling) => repel_sampled(adj, pos, dim, mass, law, sampling, out),
        None => {
            repulsion_exact_dyn(pos, dim, mass, law, out);
            Ok(())
        }
    }
}

/// The runtime-dimension twin of [`attract_and_repel`].
#[allow(clippy::too_many_arguments)]
fn attract_and_repel_dyn<T, I, A, R>(
    adj: Adjacency<'_, T, I>,
    pos: &[T],
    dim: usize,
    mass: &[T],
    edge: A,
    repulsion: R,
    params: &ForceParams<T>,
    out: &mut [T],
) -> Result<(), LayoutError>
where
    T: Scalar + BlockSum,
    I: Idx,
    A: EdgeLaw<T>,
    R: RepulsionLaw<T>,
{
    attract_dyn(adj, pos, dim, mass, edge, out)?;

    if params.use_bh {
        let tree = BhTreeDyn::build(pos, dim, mass);
        repulsion_bh_dyn(&tree, pos, mass, repulsion, params.theta, out);
        Ok(())
    } else {
        repel_pairwise_dyn(adj, pos, dim, mass, repulsion, params, out)
    }
}

/// Runtime-dimension entry point over flat row-major `(n * dim,)` slices.
pub fn update_dispatch<T: Scalar + BlockSum, I: Idx>(
    adj: Adjacency<'_, T, I>,
    pos: &[T],
    dim: usize,
    mass: &[T],
    params: &ForceParams<T>,
    out: &mut [T],
) -> Result<(), LayoutError> {
    match dim {
        1 => update_flat::<T, I, 1>(adj, pos, mass, params, out),
        2 => update_flat::<T, I, 2>(adj, pos, mass, params, out),
        3 => update_flat::<T, I, 3>(adj, pos, mass, params, out),
        _ => update_dyn::<T, I>(adj, pos, dim, mass, params, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces::testutil::{assert_rows_close, Xorshift};

    fn params() -> ForceParams<f64> {
        ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: 2.5,
                dissuade_hubs: false,
                gravity: 0.75,
                strong_gravity: false,
                lin_log: false,
            }),
            use_bh: false,
            theta: 1.2,
            n_jobs: 1,
            sampling: None,
        }
    }

    /// Triangle 0-1-2 with weights w01 = 2, w02 = 0.25, w12 = 1.75.
    fn triangle() -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>) {
        let indptr = vec![0i32, 2, 4, 6];
        let indices = vec![1i32, 2, 0, 2, 0, 1];
        let data = vec![2.0f64, 0.25, 2.0, 1.75, 0.25, 1.75];
        #[rustfmt::skip]
        let dense = vec![
            0.0f64, 2.0,  0.25,
            2.0,    0.0,  1.75,
            0.25,   1.75, 0.0,
        ];
        (indptr, indices, data, dense)
    }

    #[test]
    fn matches_manually_composed_kernels() {
        let (indptr, indices, data, _) = triangle();
        let pos = [[0.0f64, 0.5], [1.0, -2.0], [-3.0, 4.0]];
        let mass = [1.5f64, 2.5, 3.5];
        let p = ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                lin_log: true,
                dissuade_hubs: true,
                ..params().as_fa2().unwrap()
            }),
            ..params()
        };

        let mut got = [[9.0f64; 2]; 3];
        update::<f64, i32, 2>(
            Adjacency::Csr {
                indptr: &indptr,
                indices: &indices,
                data: &data,
            },
            &pos,
            &mass,
            &p,
            &mut got,
        )
        .unwrap();

        let m = p.as_fa2().unwrap();
        let mean = (1.5 + 2.5 + 3.5) / 3.0;
        let mut want = [[0.0f64; 2]; 3];
        attraction_csr(
            &indptr,
            &indices,
            &data,
            &pos,
            &mass,
            mean,
            Fa2LinLog(DissuadeHubs(true)),
            &mut want,
        );
        repulsion_exact(
            &pos,
            &mass,
            InverseSquareMass {
                scaling_ratio: m.scaling_ratio,
            },
            &mut want,
        );
        gravity(&pos, &mass, m.scaling_ratio, m.gravity, false, &mut want);

        assert_rows_close(&got, &want, 1e-15);
    }

    #[test]
    fn csr_and_dense_agree_end_to_end() {
        let (indptr, indices, data, dense) = triangle();
        let pos = [[0.0f64, 0.5], [1.0, -2.0], [-3.0, 4.0]];
        let mass = [1.5f64, 2.5, 3.5];
        let p = ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                strong_gravity: true,
                ..params().as_fa2().unwrap()
            }),
            ..params()
        };

        let mut a = [[0.0f64; 2]; 3];
        update::<f64, i32, 2>(
            Adjacency::Csr {
                indptr: &indptr,
                indices: &indices,
                data: &data,
            },
            &pos,
            &mass,
            &p,
            &mut a,
        )
        .unwrap();

        let mut b = [[0.0f64; 2]; 3];
        update::<f64, i32, 2>(Adjacency::Dense(&dense), &pos, &mass, &p, &mut b).unwrap();

        assert_rows_close(&a, &b, 1e-15);
    }

    #[test]
    fn zeroes_the_output_buffer() {
        let (indptr, indices, data, _) = triangle();
        let pos = [[0.0f64, 0.5], [1.0, -2.0], [-3.0, 4.0]];
        let mass = [1.5f64, 2.5, 3.5];

        let mut fresh = [[0.0f64; 2]; 3];
        let mut dirty = [[123.0f64, -7.0]; 3];
        for out in [&mut fresh, &mut dirty] {
            update::<f64, i32, 2>(
                Adjacency::Csr {
                    indptr: &indptr,
                    indices: &indices,
                    data: &data,
                },
                &pos,
                &mass,
                &params(),
                out,
            )
            .unwrap();
        }

        assert_rows_close(&dirty, &fresh, 1e-300);
    }

    #[test]
    fn momentum_is_conserved_without_gravity_or_hub_dissuasion() {
        let mut rng = Xorshift::new(0x0f2b_9911);
        let n = 11;
        let pos: Vec<[f64; 2]> = (0..n).map(|_| [rng.uniform(), rng.uniform()]).collect();
        let mass: Vec<f64> = (0..n).map(|_| 0.5 + rng.uniform().abs()).collect();

        let mut dense = vec![0.0f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let w = 0.25 + rng.uniform().abs();
                dense[i * n + j] = w;
                dense[j * n + i] = w;
            }
        }

        let p = ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                gravity: 0.0,
                dissuade_hubs: false,
                lin_log: true,
                ..params().as_fa2().unwrap()
            }),
            ..params()
        };
        let mut out = vec![[0.0f64; 2]; n];
        update::<f64, i32, 2>(Adjacency::Dense(&dense), &pos, &mass, &p, &mut out).unwrap();

        let mut total = [0.0f64; 2];
        let mut scale = 0.0f64;
        for row in &out {
            for k in 0..2 {
                total[k] += row[k];
                scale += row[k].abs();
            }
        }
        assert!(scale > 1.0, "forces should be non-trivial, got {scale}");
        for t in total {
            assert!(t.abs() <= 1e-12 * scale, "residual {t} vs scale {scale}");
        }
    }

    #[test]
    fn barnes_hut_theta_zero_matches_exact() {
        // theta = 0 opens every cell, so the Barnes-Hut path degenerates to
        // the exact sum up to reassociation error.
        let mut rng = Xorshift::new(0xfa2);
        let n = 120;
        let pos: Vec<[f64; 2]> = (0..n)
            .map(|_| [rng.uniform() * 5.0, rng.uniform() * 5.0])
            .collect();
        // uniform() spans [-1, 1); masses stay in [0.5, 4.0).
        let mass: Vec<f64> = (0..n).map(|_| 2.25 + 1.75 * rng.uniform()).collect();
        let dense = vec![0.0f64; n * n];

        let exact = params();
        let bh = ForceParams {
            use_bh: true,
            theta: 0.0,
            ..params()
        };

        let mut want = vec![[0.0f64; 2]; n];
        let mut got = vec![[0.0f64; 2]; n];
        update::<f64, i32, 2>(Adjacency::Dense(&dense), &pos, &mass, &exact, &mut want).unwrap();
        update::<f64, i32, 2>(Adjacency::Dense(&dense), &pos, &mass, &bh, &mut got).unwrap();

        assert_rows_close(&got, &want, 1e-12);
    }

    #[test]
    fn mismatched_lengths_are_rejected() {
        let pos = [[0.0f64, 0.5], [1.0, -2.0]];
        let mass = [1.5f64, 2.5, 3.5];
        let mut out = [[0.0f64; 2]; 2];
        let err = update::<f64, i32, 2>(
            Adjacency::Dense(&[0.0; 4]),
            &pos,
            &mass,
            &params(),
            &mut out,
        )
        .unwrap_err();

        assert!(matches!(
            err,
            LayoutError::LengthMismatch { what: "mass", .. }
        ));
    }

    #[test]
    fn dispatch_on_a_flat_slice() {
        let (indptr, indices, data, _) = triangle();
        let pos = [[0.0f64, 0.5], [1.0, -2.0], [-3.0, 4.0]];
        let mass = [1.5f64, 2.5, 3.5];
        let flat = [0.0f64, 0.5, 1.0, -2.0, -3.0, 4.0];

        let mut want = [[0.0f64; 2]; 3];
        update::<f64, i32, 2>(
            Adjacency::Csr {
                indptr: &indptr,
                indices: &indices,
                data: &data,
            },
            &pos,
            &mass,
            &params(),
            &mut want,
        )
        .unwrap();

        let mut got = [0.0f64; 6];
        update_dispatch(
            Adjacency::Csr {
                indptr: &indptr,
                indices: &indices,
                data: &data,
            },
            &flat,
            2,
            &mass,
            &params(),
            &mut got,
        )
        .unwrap();

        let (got_rows, _) = got.as_chunks::<2>();
        assert_rows_close(got_rows, &want, 1e-300);
    }

    #[test]
    fn dispatch_covers_one_and_three_dimensions() {
        let mass = [1.5f64, 2.5];
        let dense = [0.0f64, 0.5, 0.5, 0.0];

        let mut out1 = [0.0f64; 2];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&dense),
            &[1.0, 5.0],
            1,
            &mass,
            &params(),
            &mut out1,
        )
        .unwrap();
        assert!(out1[0].is_finite() && out1[1].is_finite());

        let mut out3 = [0.0f64; 6];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&dense),
            &[0.0, 0.0, 0.0, 1.0, 2.0, 2.0],
            3,
            &mass,
            &params(),
            &mut out3,
        )
        .unwrap();
        assert!(out3.iter().all(|v| v.is_finite()));

        // Dimensions without a monomorphised kernel fall through to the
        // dynamic path.
        let mut out4 = [0.0f64; 8];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&dense),
            &[0.0, 1.0, 2.0, 3.0, 1.0, 0.0, -1.0, 2.0],
            4,
            &mass,
            &params(),
            &mut out4,
        )
        .unwrap();
        assert!(out4.iter().all(|v| v.is_finite()));
        assert!(out4.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn ragged_flat_slices_are_rejected() {
        let mass = [1.5f64, 2.5];
        let dense = [0.0f64, 0.5, 0.5, 0.0];
        let err = update_dispatch::<f64, i32>(
            Adjacency::Dense(&dense),
            &[0.0, 1.0, 2.0],
            2,
            &mass,
            &params(),
            &mut [0.0; 4],
        )
        .unwrap_err();

        assert!(matches!(err, LayoutError::RaggedRows { what: "pos", .. }));
    }

    /// Reference outputs of `exact_forces` in `openGraphVis/forceatlas2.py` for
    /// the fixture below, one entry per (lin_log, dissuade_hubs,
    /// strong_gravity) combination.
    ///
    /// Rows 0 and 1 sit 0.004 apart, inside the distance floor; rows 3 and 4
    /// are coincident.
    #[test]
    fn matches_frozen_numpy_oracle() {
        let pos = [
            [0.0f64, 0.5],
            [0.004, 0.5],
            [1.0, -2.0],
            [-3.0, 4.0],
            [-3.0, 4.0],
        ];
        let mass = [1.5f64, 2.5, 3.5, 0.75, 4.25];
        #[rustfmt::skip]
        let adj = [
            0.0f64, 2.0,  0.25, 0.0, 1.25,
            2.0,    0.0,  1.75, 0.5, 0.0,
            0.25,   1.75, 0.0,  3.0, 0.0,
            0.0,    0.5,  3.0,  0.0, 0.75,
            1.25,   0.0,  0.0,  0.75, 0.0,
        ];

        let cases: [(bool, bool, bool, [[f64; 2]; 5]); 8] = [
            (
                false,
                false,
                false,
                [
                    [-377.65528600405685, 4.062626774847871],
                    [376.62217502368435, -2.089768985187935],
                    [-6.982720762721085, 8.22251300055854],
                    [12.275734480232469, -18.20836591250853],
                    [-3.198837945349352, 4.360926495784992],
                ],
            ),
            (
                false,
                false,
                true,
                [
                    [-377.65528600405685, 3.781376774847871],
                    [376.61842454370736, -2.558578982308089],
                    [-12.371285074533695, 18.99964162418376],
                    [16.156984480232467, -23.38336591250853],
                    [18.79491205465065, -24.96407350421501],
                ],
            ),
            (
                false,
                true,
                false,
                [
                    [-379.9832860040568, 6.562626774847871],
                    [376.62217502368435, -2.089768985187935],
                    [-2.984720762721085, 1.651084429129969],
                    [43.78040114689913, -64.29169924584187],
                    [-4.742955592408175, 6.162397084020285],
                ],
            ),
            (
                false,
                true,
                true,
                [
                    [-379.9832860040568, 6.281376774847871],
                    [376.61842454370736, -2.558578982308089],
                    [-8.373285074533696, 12.42821305275519],
                    [47.66165114689913, -69.46669924584188],
                    [17.250794407591826, -23.162602915979715],
                ],
            ),
            (
                true,
                false,
                false,
                [
                    [-375.43690679550093, 1.646085568375832],
                    [376.6653195525688, -0.9333695793545107],
                    [2.5394123736098897, -7.095570023125078],
                    [2.839207221369681, -4.368458972246229],
                    [-5.545967560257864, 7.099244379844923],
                ],
            ),
            (
                true,
                false,
                true,
                [
                    [-375.43690679550093, 1.364835568375832],
                    [376.6615690725918, -1.4021795764746645],
                    [-2.849151938202721, 3.681558600500143],
                    [6.720457221369681, -9.54345897224623],
                    [16.447782439742134, -22.225755620155077],
                ],
            ),
            (
                true,
                true,
                false,
                [
                    [-376.28598732313037, 2.5350580973944723],
                    [376.6653195525688, -0.9333695793545107],
                    [3.8168029060867537, -9.290403444929758],
                    [12.32531028402318, -18.15867611163419],
                    [-6.123620071766124, 7.773172309937892],
                ],
            ),
            (
                true,
                true,
                true,
                [
                    [-376.28598732313037, 2.2538080973944723],
                    [376.6615690725918, -1.4021795764746645],
                    [-1.5717614057258569, 1.4867251786954618],
                    [16.20656028402318, -23.33367611163419],
                    [15.870129928233876, -21.551827690062108],
                ],
            ),
        ];

        // Same graph in CSR form, zeros dropped.
        let n = mass.len();
        let mut indptr = vec![0i64];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let w = adj[i * n + j];
                if w != 0.0 {
                    indices.push(j as i64);
                    data.push(w);
                }
            }
            indptr.push(indices.len() as i64);
        }

        for (lin_log, dissuade_hubs, strong_gravity, want) in cases {
            let p = ForceParams {
                model: ForceModel::ForceAtlas2(Fa2Model {
                    scaling_ratio: 2.5,
                    dissuade_hubs,
                    gravity: 0.75,
                    strong_gravity,
                    lin_log,
                }),
                use_bh: false,
                theta: 1.2,
                n_jobs: 1,
                sampling: None,
            };

            let mut dense_out = [[0.0f64; 2]; 5];
            update::<f64, i64, 2>(Adjacency::Dense(&adj), &pos, &mass, &p, &mut dense_out).unwrap();
            assert_rows_close(&dense_out, &want, 1e-13);

            let mut csr_out = [[0.0f64; 2]; 5];
            update::<f64, i64, 2>(
                Adjacency::Csr {
                    indptr: &indptr,
                    indices: &indices,
                    data: &data,
                },
                &pos,
                &mass,
                &p,
                &mut csr_out,
            )
            .unwrap();
            assert_rows_close(&csr_out, &want, 1e-13);
        }
    }

    #[test]
    fn f32_end_to_end_smoke() {
        let p = ForceParams::<f32> {
            model: ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: 2.5,
                dissuade_hubs: true,
                gravity: 0.75,
                strong_gravity: false,
                lin_log: true,
            }),
            use_bh: false,
            theta: 1.2,
            n_jobs: 1,
            sampling: None,
        };
        let dense = [0.0f32, 0.5, 0.5, 0.0];
        let pos = [[0.0f32, 0.0], [3.0, 4.0]];
        let mass = [2.0f32, 8.0];

        let mut got = [[0.0f32; 2]; 2];
        update::<f32, i32, 2>(Adjacency::Dense(&dense), &pos, &mass, &p, &mut got).unwrap();

        // Row 0: attraction 0.5*ln(6)/5*(3,4) scaled by 5/2, repulsion
        // 2.5*8*2/25*(3,4) subtracted, gravity zero at the origin.
        let a = 0.5 * 6.0f64.ln() / 5.0 * 2.5;
        let r = 2.5 * 8.0 * 2.0 / 25.0;
        let want = [(a - r) * 3.0, (a - r) * 4.0];
        for k in 0..2 {
            assert!(
                (got[0][k] as f64 - want[k]).abs() < 1e-4 * want[k].abs(),
                "component {k}: got {}, want {}",
                got[0][k],
                want[k]
            );
        }
    }

    /// `(indptr, indices, data, pos, mass)`.
    type SampledFixture = (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>);

    /// A ring of `n` nodes with chords, weighted, and a jittered layout of
    /// it in `dim` dimensions with non-uniform masses.
    fn sampled_fixture(n: usize, dim: usize) -> SampledFixture {
        let mut rows: Vec<Vec<(i64, f64)>> = vec![Vec::new(); n];
        for i in 0..n {
            for step in [1usize, 5] {
                let j = (i + step) % n;
                let w = 0.5 + ((i * 7 + step) % 5) as f64 * 0.25;
                rows[i].push((j as i64, w));
                rows[j].push((i as i64, w));
            }
        }
        let mut indptr = vec![0i64];
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for row in &mut rows {
            row.sort_by_key(|e| e.0);
            for &(j, w) in row.iter() {
                indices.push(j);
                data.push(w);
            }
            indptr.push(indices.len() as i64);
        }
        let mut rng = Xorshift::new(0x5a5a);
        let pos = (0..n * dim).map(|_| 2.0 * rng.uniform()).collect();
        let mass = (0..n).map(|_| 0.25 + rng.uniform().abs()).collect();
        (indptr, indices, data, pos, mass)
    }

    fn sampled_params(
        model: ForceModel<f64>,
        kind: SamplerKind,
        n_jobs: usize,
    ) -> ForceParams<f64> {
        ForceParams {
            model,
            use_bh: false,
            theta: 0.5,
            n_jobs,
            sampling: Some(Sampling {
                kind,
                negatives_per_edge: 3,
                seed: 17,
                iteration: 4,
            }),
        }
    }

    fn sampled_models() -> Vec<ForceModel<f64>> {
        vec![
            ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: 2.5,
                dissuade_hubs: false,
                gravity: 0.75,
                strong_gravity: false,
                lin_log: false,
            }),
            ForceModel::SpringElectrical(SpringModel {
                k: 0.4,
                repulsion_strength: 0.16,
            }),
            ForceModel::Noack(NoackModel {
                a: 1.0,
                r: 0.0,
                repulsion_strength: 1.0,
                dist_floor: 0.01,
            }),
            ForceModel::TFdp(TFdpModel {
                alpha: 0.1,
                beta: 8.0,
                repulsion_strength: 3.0,
            }),
        ]
    }

    fn sampler_kinds(dim: usize) -> Vec<SamplerKind> {
        let mut direction = [0.0f64; MAX_SAMPLING_DIM];
        for (k, d) in direction.iter_mut().take(dim).enumerate() {
            *d = 1.0 / (k as f64 + 1.5);
        }
        vec![
            SamplerKind::Uniform,
            SamplerKind::Projection {
                range: 9,
                scale: 0.6,
                direction,
            },
        ]
    }

    /// The const-generic and runtime-dimension paths share the sampled
    /// kernel, and the rest of the update was already bit-equal, so the two
    /// agree to the bit at every dimension both serve.
    #[test]
    fn sampled_const_and_dyn_paths_are_bit_equal() {
        let n = 40;
        for dim in 1..=3 {
            let (indptr, indices, data, pos, mass) = sampled_fixture(n, dim);
            let adj = Adjacency::Csr {
                indptr: &indptr,
                indices: &indices,
                data: &data,
            };
            for model in sampled_models() {
                for kind in sampler_kinds(dim) {
                    let p = sampled_params(model, kind, 1);
                    let mut via_const = vec![0.0f64; n * dim];
                    update_dispatch(adj, &pos, dim, &mass, &p, &mut via_const).unwrap();
                    let mut via_dyn = vec![0.0f64; n * dim];
                    update_dyn(adj, &pos, dim, &mass, &p, &mut via_dyn).unwrap();
                    assert_eq!(via_const, via_dyn, "dim {dim}, {model:?}, {kind:?}");
                    assert!(via_const.iter().all(|v| v.is_finite()));
                }
            }
        }
    }

    /// Every pool width draws the same negatives and sums them in the same
    /// order.
    #[test]
    fn sampled_updates_do_not_depend_on_n_jobs() {
        let (n, dim) = (60, 4);
        let (indptr, indices, data, pos, mass) = sampled_fixture(n, dim);
        let adj = Adjacency::Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        for model in sampled_models() {
            for kind in sampler_kinds(dim) {
                let run = |jobs| {
                    let mut out = vec![0.0f64; n * dim];
                    let p = sampled_params(model, kind, jobs);
                    update_dispatch(adj, &pos, dim, &mass, &p, &mut out).unwrap();
                    out
                };
                let one = run(1);
                for jobs in [2, 5, 0] {
                    assert_eq!(one, run(jobs), "{model:?}, {kind:?}, n_jobs {jobs}");
                }
            }
        }
    }

    /// A different iteration draws different negatives; the same one draws
    /// the same.
    #[test]
    fn the_iteration_reseeds_the_draws() {
        let (n, dim) = (30, 2);
        let (indptr, indices, data, pos, mass) = sampled_fixture(n, dim);
        let adj = Adjacency::Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let model = sampled_models()[0];
        let run = |iteration| {
            let mut p = sampled_params(model, SamplerKind::Uniform, 1);
            p.sampling.as_mut().unwrap().iteration = iteration;
            let mut out = vec![0.0f64; n * dim];
            update_dispatch(adj, &pos, dim, &mass, &p, &mut out).unwrap();
            out
        };
        assert_eq!(run(3), run(3));
        assert_ne!(run(3), run(4));
    }

    #[test]
    fn the_unserved_repulsion_combinations_are_errors() {
        let (n, dim) = (10, 2);
        let (indptr, indices, data, pos, mass) = sampled_fixture(n, dim);
        let adj = Adjacency::Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let mut out = vec![0.0f64; n * dim];

        let mut both = sampled_params(sampled_models()[0], SamplerKind::Uniform, 1);
        both.use_bh = true;
        assert!(matches!(
            update_dispatch(adj, &pos, dim, &mass, &both, &mut out),
            Err(LayoutError::SamplingWithBarnesHut)
        ));

        let mut tfdp_bh = sampled_params(sampled_models()[3], SamplerKind::Uniform, 1);
        tfdp_bh.sampling = None;
        tfdp_bh.use_bh = true;
        assert!(matches!(
            update_dispatch(adj, &pos, dim, &mass, &tfdp_bh, &mut out),
            Err(LayoutError::NoBarnesHut(_))
        ));
        assert!(matches!(
            update_dyn(adj, &pos, dim, &mass, &tfdp_bh, &mut out),
            Err(LayoutError::NoBarnesHut(_))
        ));
    }
}
