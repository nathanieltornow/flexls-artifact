//! Intermediate representation: generic DAG, logical ops, physical ops,
//! lattice state machine, circuit wrapper, and translation-validation
//! (`certify`, which checks a physical program implements a logical circuit).

pub mod certify;
pub mod circuit;
pub mod clock;
pub mod dag;
pub mod frame;
pub mod logical;
pub mod physical;
pub mod state;

pub use certify::{certify, CertificationError};
