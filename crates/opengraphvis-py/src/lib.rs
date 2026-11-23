//! Python bindings for the ForceAtlas2 update kernels.
//!
//! Arrays cross the boundary without being copied: every input is borrowed
//! as a C-contiguous slice and the result is a single freshly allocated
//! `(n, D)` array. Column indices in `indices` are not bounds-checked; the
//! caller must supply a well-formed CSR triple, which `openGraphVis._backend`
//! guarantees by taking it straight from a scipy sparse matrix.

use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use opengraphvis_core::block_sum::BlockSum;
use opengraphvis_core::{
    descent_terms, descent_terms_dyn, update_dispatch, Adjacency, Fa2Model, ForceModel,
    ForceParams, Idx, LayoutError, NoackModel, SamplerKind, Sampling, Scalar, SpringModel,
    TFdpModel, MAX_SAMPLING_DIM,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// Float element types the bindings dispatch over.
trait FloatArg: Scalar + BlockSum + Element {
    /// NumPy spelling of the dtype, for error messages.
    const NAME: &'static str;

    fn cast(value: f64) -> Self;
}

impl FloatArg for f32 {
    const NAME: &'static str = "float32";

    fn cast(value: f64) -> Self {
        value as f32
    }
}

impl FloatArg for f64 {
    const NAME: &'static str = "float64";

    fn cast(value: f64) -> Self {
        value
    }
}

/// Integer element types accepted for CSR index arrays.
trait IdxArg: Idx + Element {
    const NAME: &'static str;
}

impl IdxArg for i32 {
    const NAME: &'static str = "int32";
}

impl IdxArg for i64 {
    const NAME: &'static str = "int64";
}

/// Which force model the caller asked for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    ForceAtlas2,
    SpringElectrical,
    Noack,
    TFdp,
}

impl ModelKind {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "fa2" | "forceatlas2" => Ok(ModelKind::ForceAtlas2),
            "spring_electrical" | "spring" => Ok(ModelKind::SpringElectrical),
            "noack" => Ok(ModelKind::Noack),
            "tfdp" => Ok(ModelKind::TFdp),
            other => Err(PyValueError::new_err(format!(
                "unknown model {other:?}; expected 'fa2', 'spring_electrical', 'noack' or 'tfdp'"
            ))),
        }
    }
}

/// Force-model keywords, held in f64 until the element type is known.
///
/// Every model's knobs share one struct because the boundary takes them as
/// keywords and a keyword only means anything to the model that reads it. The
/// unused ones are ignored rather than rejected: the Python layer decides
/// which model is running and passes only what that model defines.
#[derive(Clone, Copy)]
struct Knobs {
    model: ModelKind,
    scaling_ratio: f64,
    dissuade_hubs: bool,
    gravity: f64,
    strong_gravity: bool,
    lin_log: bool,
    k: f64,
    repulsion_strength: f64,
    a: f64,
    r: f64,
    dist_floor: f64,
    alpha: f64,
    beta: f64,
    use_bh: bool,
    theta: f64,
    n_jobs: usize,
    sampling: Option<Sampling>,
}

/// Parse the sampling keywords into the core's description of them.
///
/// `sampler` is `None` for exact or Barnes-Hut repulsion, `"uniform"` or
/// `"projection"`; the projection sampler also needs a `direction` with one
/// entry per layout dimension, which the Python layer draws from the seed and
/// iteration so that the NumPy reference can draw the same one.
#[allow(clippy::too_many_arguments)]
fn parse_sampling(
    sampler: Option<&str>,
    negative_samples: usize,
    seed: u64,
    iteration: u64,
    selection_range: usize,
    sample_scale: f64,
    direction: Option<Vec<f64>>,
) -> PyResult<Option<Sampling>> {
    let kind = match sampler {
        None => return Ok(None),
        Some("uniform") => SamplerKind::Uniform,
        Some("projection") => {
            let given = direction
                .ok_or_else(|| PyValueError::new_err("the projection sampler needs a direction"))?;
            if given.len() > MAX_SAMPLING_DIM {
                return Err(PyValueError::new_err(format!(
                    "projection sampling supports up to {MAX_SAMPLING_DIM} dimensions, not {}",
                    given.len()
                )));
            }
            let mut direction = [0.0f64; MAX_SAMPLING_DIM];
            direction[..given.len()].copy_from_slice(&given);
            if selection_range == 0 {
                return Err(PyValueError::new_err("selection_range must be positive"));
            }
            SamplerKind::Projection {
                range: selection_range,
                scale: sample_scale,
                direction,
            }
        }
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown sampler {other:?}; expected 'uniform' or 'projection'"
            )))
        }
    };
    if negative_samples == 0 {
        return Err(PyValueError::new_err("negative_samples must be positive"));
    }
    Ok(Some(Sampling {
        kind,
        negatives_per_edge: negative_samples,
        seed,
        iteration,
    }))
}

impl Knobs {
    fn to_params<T: FloatArg>(self) -> ForceParams<T> {
        let model = match self.model {
            ModelKind::ForceAtlas2 => ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: T::cast(self.scaling_ratio),
                dissuade_hubs: self.dissuade_hubs,
                gravity: T::cast(self.gravity),
                strong_gravity: self.strong_gravity,
                lin_log: self.lin_log,
            }),
            ModelKind::SpringElectrical => ForceModel::SpringElectrical(SpringModel {
                k: T::cast(self.k),
                repulsion_strength: T::cast(self.repulsion_strength),
            }),
            ModelKind::Noack => ForceModel::Noack(NoackModel {
                a: T::cast(self.a),
                r: T::cast(self.r),
                repulsion_strength: T::cast(self.repulsion_strength),
                dist_floor: T::cast(self.dist_floor),
            }),
            ModelKind::TFdp => ForceModel::TFdp(TFdpModel {
                alpha: T::cast(self.alpha),
                beta: T::cast(self.beta),
                repulsion_strength: T::cast(self.repulsion_strength),
            }),
        };
        ForceParams {
            model,
            use_bh: self.use_bh,
            theta: T::cast(self.theta),
            n_jobs: self.n_jobs,
            sampling: self.sampling,
        }
    }
}

/// Translate the Python worker count into the core's `n_jobs`.
///
/// `-1` is the scikit-learn spelling of "every core" and joins `0` in mapping
/// to the core's own 0; any other negative value is a mistake rather than a
/// shorthand.
fn worker_count(n_jobs: i64) -> PyResult<usize> {
    match n_jobs {
        -1 | 0 => Ok(0),
        j if j > 0 => Ok(j as usize),
        _ => Err(PyValueError::new_err(format!(
            "n_jobs must be -1, 0, or a positive integer, got {n_jobs}"
        ))),
    }
}

fn kernel_error(err: LayoutError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn as_array1<'py, T: Element>(
    obj: &Bound<'py, PyAny>,
    what: &str,
    dtype: &str,
) -> PyResult<PyReadonlyArray1<'py, T>> {
    match obj.downcast::<PyArray1<T>>() {
        Ok(arr) => Ok(arr.readonly()),
        Err(_) => Err(PyTypeError::new_err(format!(
            "{what} must be a 1-dimensional {dtype} array"
        ))),
    }
}

fn as_array2<'py, T: Element>(
    obj: &Bound<'py, PyAny>,
    what: &str,
    dtype: &str,
) -> PyResult<PyReadonlyArray2<'py, T>> {
    match obj.downcast::<PyArray2<T>>() {
        Ok(arr) => Ok(arr.readonly()),
        Err(_) => Err(PyTypeError::new_err(format!(
            "{what} must be a 2-dimensional {dtype} array"
        ))),
    }
}

fn slice1<'a, T: Element>(arr: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be C-contiguous")))
}

fn slice2<'a, T: Element>(arr: &'a PyReadonlyArray2<'_, T>, what: &str) -> PyResult<&'a [T]> {
    // `as_slice` accepts anything memory-contiguous, including a
    // Fortran-ordered array whose buffer would then be read with the axes
    // interleaved; row-major layout has to be checked explicitly.
    if !arr.as_array().is_standard_layout() {
        return Err(PyValueError::new_err(format!(
            "{what} must be C-contiguous"
        )));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be C-contiguous")))
}

/// Borrows the inputs, runs one update step with the GIL released, and
/// returns the result as a fresh `(n, D)` array.
fn run<'py, T: FloatArg, I: IdxArg>(
    py: Python<'py>,
    adj: Adjacency<'_, T, I>,
    embedding: &PyReadonlyArray2<'py, T>,
    mass: &PyReadonlyArray1<'py, T>,
    knobs: Knobs,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let n = embedding.shape()[0];
    let dim = embedding.shape()[1];

    let pos = slice2(embedding, "embedding")?;
    let mass = slice1(mass, "mass")?;
    if mass.len() != n {
        return Err(PyValueError::new_err(format!(
            "mass has length {}, expected {n} to match the embedding",
            mass.len()
        )));
    }

    let params = knobs.to_params::<T>();
    let mut out = vec![T::cast(0.0); n * dim];
    py.detach(|| update_dispatch(adj, pos, dim, mass, &params, &mut out))
        .map_err(kernel_error)?;

    out.into_pyarray(py).reshape([n, dim])
}

fn csr_run<'py, T: FloatArg, I: IdxArg>(
    py: Python<'py>,
    indptr: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    data: &PyReadonlyArray1<'py, T>,
    embedding: &PyReadonlyArray2<'py, T>,
    mass: &PyReadonlyArray1<'py, T>,
    knobs: Knobs,
) -> PyResult<Bound<'py, PyAny>> {
    let indptr = as_array1::<I>(indptr, "indptr", I::NAME)?;
    let indices = as_array1::<I>(indices, "indices", I::NAME)?;

    let indptr = slice1(&indptr, "indptr")?;
    let indices = slice1(&indices, "indices")?;
    let data = slice1(data, "data")?;

    let n = embedding.shape()[0];
    if indptr.len() != n + 1 {
        return Err(PyValueError::new_err(format!(
            "indptr has length {}, expected {} for {n} rows",
            indptr.len(),
            n + 1
        )));
    }
    if data.len() != indices.len() {
        return Err(PyValueError::new_err(format!(
            "data has length {}, expected {} to match indices",
            data.len(),
            indices.len()
        )));
    }

    let adj = Adjacency::Csr {
        indptr,
        indices,
        data,
    };
    Ok(run(py, adj, embedding, mass, knobs)?.into_any())
}

fn csr_typed<'py, T: FloatArg>(
    py: Python<'py>,
    indptr: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    embedding: PyReadonlyArray2<'py, T>,
    mass: &Bound<'py, PyAny>,
    knobs: Knobs,
) -> PyResult<Bound<'py, PyAny>> {
    let data = as_array1::<T>(data, "data", T::NAME)?;
    let mass = as_array1::<T>(mass, "mass", T::NAME)?;

    if indptr.downcast::<PyArray1<i64>>().is_ok() {
        csr_run::<T, i64>(py, indptr, indices, &data, &embedding, &mass, knobs)
    } else if indptr.downcast::<PyArray1<i32>>().is_ok() {
        csr_run::<T, i32>(py, indptr, indices, &data, &embedding, &mass, knobs)
    } else {
        Err(PyTypeError::new_err(
            "indptr must be a 1-dimensional int32 or int64 array",
        ))
    }
}

fn dense_typed<'py, T: FloatArg>(
    py: Python<'py>,
    adj: &Bound<'py, PyAny>,
    embedding: PyReadonlyArray2<'py, T>,
    mass: &Bound<'py, PyAny>,
    knobs: Knobs,
) -> PyResult<Bound<'py, PyAny>> {
    let adj = as_array2::<T>(adj, "adj", T::NAME)?;
    let mass = as_array1::<T>(mass, "mass", T::NAME)?;

    let n = embedding.shape()[0];
    let shape = adj.shape();
    if shape[0] != n || shape[1] != n {
        return Err(PyValueError::new_err(format!(
            "adj has shape ({}, {}), expected ({n}, {n})",
            shape[0], shape[1]
        )));
    }

    let adj = Adjacency::<T, i32>::Dense(slice2(&adj, "adj")?);
    Ok(run(py, adj, &embedding, &mass, knobs)?.into_any())
}

/// One update step for a CSR adjacency.
///
/// `n_jobs` sets the worker count of the repulsion kernels; `-1` and `0` both
/// mean one worker per core. The result is bitwise identical for every value.
#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, embedding, mass, *,
    model = "fa2",
    scaling_ratio = 2.0,
    dissuade_hubs = false,
    gravity = 1.0,
    strong_gravity = false,
    lin_log = false,
    k = 1.0,
    repulsion_strength = 1.0,
    a = 1.0,
    r = 0.0,
    dist_floor = 0.01,
    alpha = 0.1,
    beta = 8.0,
    use_bh = false,
    theta = 0.5,
    n_jobs = 1,
    sampler = None,
    negative_samples = 3,
    seed = 0,
    iteration = 0,
    selection_range = 200_000,
    sample_scale = 1.0,
    direction = None,
))]
#[allow(clippy::too_many_arguments)]
fn update_csr<'py>(
    py: Python<'py>,
    indptr: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    embedding: &Bound<'py, PyAny>,
    mass: &Bound<'py, PyAny>,
    model: &str,
    scaling_ratio: f64,
    dissuade_hubs: bool,
    gravity: f64,
    strong_gravity: bool,
    lin_log: bool,
    k: f64,
    repulsion_strength: f64,
    a: f64,
    r: f64,
    dist_floor: f64,
    alpha: f64,
    beta: f64,
    use_bh: bool,
    theta: f64,
    n_jobs: i64,
    sampler: Option<&str>,
    negative_samples: usize,
    seed: u64,
    iteration: u64,
    selection_range: usize,
    sample_scale: f64,
    direction: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let knobs = Knobs {
        model: ModelKind::parse(model)?,
        scaling_ratio,
        dissuade_hubs,
        gravity,
        strong_gravity,
        lin_log,
        k,
        repulsion_strength,
        a,
        r,
        dist_floor,
        alpha,
        beta,
        use_bh,
        theta,
        n_jobs: worker_count(n_jobs)?,
        sampling: parse_sampling(
            sampler,
            negative_samples,
            seed,
            iteration,
            selection_range,
            sample_scale,
            direction,
        )?,
    };

    if let Ok(arr) = embedding.downcast::<PyArray2<f64>>() {
        csr_typed::<f64>(py, indptr, indices, data, arr.readonly(), mass, knobs)
    } else if let Ok(arr) = embedding.downcast::<PyArray2<f32>>() {
        csr_typed::<f32>(py, indptr, indices, data, arr.readonly(), mass, knobs)
    } else {
        Err(PyTypeError::new_err(
            "embedding must be a 2-dimensional float32 or float64 array",
        ))
    }
}

/// One update step for a dense `n x n` adjacency.
///
/// `n_jobs` sets the worker count of the repulsion kernels; `-1` and `0` both
/// mean one worker per core. The result is bitwise identical for every value.
#[pyfunction]
#[pyo3(signature = (
    adj, embedding, mass, *,
    model = "fa2",
    scaling_ratio = 2.0,
    dissuade_hubs = false,
    gravity = 1.0,
    strong_gravity = false,
    lin_log = false,
    k = 1.0,
    repulsion_strength = 1.0,
    a = 1.0,
    r = 0.0,
    dist_floor = 0.01,
    alpha = 0.1,
    beta = 8.0,
    use_bh = false,
    theta = 0.5,
    n_jobs = 1,
    sampler = None,
    negative_samples = 3,
    seed = 0,
    iteration = 0,
    selection_range = 200_000,
    sample_scale = 1.0,
    direction = None,
))]
#[allow(clippy::too_many_arguments)]
fn update_dense<'py>(
    py: Python<'py>,
    adj: &Bound<'py, PyAny>,
    embedding: &Bound<'py, PyAny>,
    mass: &Bound<'py, PyAny>,
    model: &str,
    scaling_ratio: f64,
    dissuade_hubs: bool,
    gravity: f64,
    strong_gravity: bool,
    lin_log: bool,
    k: f64,
    repulsion_strength: f64,
    a: f64,
    r: f64,
    dist_floor: f64,
    alpha: f64,
    beta: f64,
    use_bh: bool,
    theta: f64,
    n_jobs: i64,
    sampler: Option<&str>,
    negative_samples: usize,
    seed: u64,
    iteration: u64,
    selection_range: usize,
    sample_scale: f64,
    direction: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let knobs = Knobs {
        model: ModelKind::parse(model)?,
        scaling_ratio,
        dissuade_hubs,
        gravity,
        strong_gravity,
        lin_log,
        k,
        repulsion_strength,
        a,
        r,
        dist_floor,
        alpha,
        beta,
        use_bh,
        theta,
        n_jobs: worker_count(n_jobs)?,
        sampling: parse_sampling(
            sampler,
            negative_samples,
            seed,
            iteration,
            selection_range,
            sample_scale,
            direction,
        )?,
    };

    if let Ok(arr) = embedding.downcast::<PyArray2<f64>>() {
        dense_typed::<f64>(py, adj, arr.readonly(), mass, knobs)
    } else if let Ok(arr) = embedding.downcast::<PyArray2<f32>>() {
        dense_typed::<f32>(py, adj, arr.readonly(), mass, knobs)
    } else {
        Err(PyTypeError::new_err(
            "embedding must be a 2-dimensional float32 or float64 array",
        ))
    }
}

/// The per-node terms of one adaptive-speed step, in a single pass.
///
/// Returns `(swing, swing_term, traction_term)`, where `swing[i]` is
/// `‖previous[i] − update[i]‖`, `swing_term[i]` is `mass[i]·swing[i]` and
/// `traction_term[i]` is `half_mass[i]·‖previous[i] + update[i]‖`.
///
/// The sums are deliberately left to the caller: returning the terms rather
/// than their totals keeps NumPy's pairwise summation, and with it the exact
/// rounding the driver had before.
#[pyfunction]
fn descent_step_terms<'py>(
    py: Python<'py>,
    previous: &Bound<'py, PyAny>,
    update: &Bound<'py, PyAny>,
    mass: &Bound<'py, PyAny>,
    half_mass: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(prev) = previous.downcast::<PyArray2<f32>>() {
        terms_typed::<f32>(py, prev.readonly(), update, mass, half_mass)
    } else if let Ok(prev) = previous.downcast::<PyArray2<f64>>() {
        terms_typed::<f64>(py, prev.readonly(), update, mass, half_mass)
    } else {
        Err(PyTypeError::new_err(
            "previous must be a 2-dimensional float32 or float64 array",
        ))
    }
}

fn terms_typed<'py, T: FloatArg>(
    py: Python<'py>,
    previous: PyReadonlyArray2<'py, T>,
    update: &Bound<'py, PyAny>,
    mass: &Bound<'py, PyAny>,
    half_mass: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let update = as_array2::<T>(update, "update", T::NAME)?;
    let mass = as_array1::<T>(mass, "mass", T::NAME)?;
    let half_mass = as_array1::<T>(half_mass, "half_mass", T::NAME)?;

    let dim = previous.shape()[1];
    let n = mass.len();
    if update.shape() != previous.shape() {
        return Err(PyValueError::new_err(
            "previous and update must have the same shape",
        ));
    }
    if previous.shape()[0] != n || half_mass.len() != n {
        return Err(PyValueError::new_err(
            "mass and half_mass must have one entry per row",
        ));
    }
    let (prev_s, upd_s) = (slice2(&previous, "previous")?, slice2(&update, "update")?);
    let (mass_s, half_s) = (slice1(&mass, "mass")?, slice1(&half_mass, "half_mass")?);

    let mut swing = vec![T::zero(); n];
    let mut swing_term = vec![T::zero(); n];
    let mut traction = vec![T::zero(); n];

    if dim == 0 {
        return Err(PyValueError::new_err(
            "descent terms need at least one component, not 0",
        ));
    }

    py.detach(|| match dim {
        1 => {
            let (p, _) = prev_s.as_chunks::<1>();
            let (u, _) = upd_s.as_chunks::<1>();
            descent_terms::<T, 1>(
                p,
                u,
                mass_s,
                half_s,
                &mut swing,
                &mut swing_term,
                &mut traction,
            )
        }
        2 => {
            let (p, _) = prev_s.as_chunks::<2>();
            let (u, _) = upd_s.as_chunks::<2>();
            descent_terms::<T, 2>(
                p,
                u,
                mass_s,
                half_s,
                &mut swing,
                &mut swing_term,
                &mut traction,
            )
        }
        3 => {
            let (p, _) = prev_s.as_chunks::<3>();
            let (u, _) = upd_s.as_chunks::<3>();
            descent_terms::<T, 3>(
                p,
                u,
                mass_s,
                half_s,
                &mut swing,
                &mut swing_term,
                &mut traction,
            )
        }
        // Dimensions without a monomorphised kernel take the runtime twin,
        // which rounds as the const kernel does.
        _ => descent_terms_dyn::<T>(
            prev_s,
            upd_s,
            dim,
            mass_s,
            half_s,
            &mut swing,
            &mut swing_term,
            &mut traction,
        ),
    });

    let out = (
        swing.into_pyarray(py),
        swing_term.into_pyarray(py),
        traction.into_pyarray(py),
    );
    Ok(out.into_pyobject(py)?.into_any())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(update_csr, m)?)?;
    m.add_function(wrap_pyfunction!(update_dense, m)?)?;
    m.add_function(wrap_pyfunction!(descent_step_terms, m)?)?;
    Ok(())
}
