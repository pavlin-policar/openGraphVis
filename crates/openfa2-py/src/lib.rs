use pyo3::prelude::*;

/// Placeholder proving the extension builds and imports; the force kernels
/// land in later milestones.
#[pyfunction]
fn _scaffold_ok() -> bool {
    true
}

#[pymodule]
fn _libfa2(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_scaffold_ok, m)?)?;
    Ok(())
}
