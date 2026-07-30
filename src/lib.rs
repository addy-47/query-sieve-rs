//! Query Sieve — lightweight binary generic/semantic and 4-class memory scope query classification engine.

pub mod config;
pub mod error;
pub mod generic;
pub mod memory_scope;

pub use config::ClassifierConfig;
pub use error::ClassifierError;
pub use generic::{Classification, GenericSemanticClassifier};
pub use memory_scope::{MemoryScope, MemoryScopeClassifier};
