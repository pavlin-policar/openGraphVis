pub mod bh;
pub mod block_sum;
pub mod descent;
pub mod forces;
pub mod gradient;
pub mod laws;
pub mod morton;
pub mod parallel;
pub mod params;
pub mod scalar;
pub mod tree;
pub mod tree_dyn;

pub use bh::repulsion_bh;
pub use descent::descent_terms;
pub use gradient::{update, update_dispatch, update_dyn, Adjacency, Fa2Error};
pub use laws::{
    DissuadeHubs, EdgeLaw, Fa2LinLog, Fa2Linear, InverseSquare, InverseSquareMass, RepulsionLaw,
    SpringAttraction,
};
pub use parallel::run_with_n_jobs;
pub use params::{Fa2Model, ForceModel, ForceParams, SpringModel};
pub use scalar::{Idx, Scalar};
pub use tree::{BhNode, BhTree};
pub use tree_dyn::{BhNodeDyn, BhTreeDyn, MAX_BH_DIM};
