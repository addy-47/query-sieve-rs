//! Query Sieve — a lightweight binary classifier that filters chit-chat from durable knowledge.
//!
//! Categorizes user queries as GENERIC or SEMANTIC:
//! - **GENERIC**: Greetings, commands, chit-chat, filler — no durable knowledge value.
//! - **SEMANTIC**: Facts, preferences, relationships, meaningful information worth storing.
//!
//! Uses ONNX Runtime via the `ort` crate with a HuggingFace tokenizer.
//! Designed for <17ms P99 CPU inference on short text queries (English + Hindi).
//!
//! Sentences longer than 10 words bypass the model entirely and return SEMANTIC,
//! since long sentences almost always contain durable information.
//!
//! ## Quick start
//!
//! ```rust,no_run
//! use query_sieve::{GenericSemanticClassifier, Classification};
//!
//! let classifier = GenericSemanticClassifier::load(
//!     "models/model_quantized.onnx",
//!     "models/tokenizer.json",
//! ).unwrap();
//!
//! match classifier.classify("my name is John").unwrap() {
//!     Classification::Semantic => println!("Store in memory"),
//!     Classification::Generic => println!("Skip, no durable value"),
//! }
//! ```
//!
//! ## HuggingFace
//!
//! - Model: <https://huggingface.co/query-sieve/query-sieve-classifier>
//! - Dataset: <https://huggingface.co/datasets/query-sieve/query-sieve-dataset>

mod classifier;
mod error;

pub use classifier::{ClassifierConfig, GenericSemanticClassifier};
pub use error::ClassifierError;

// Re-export key types for convenience
pub use classifier::Classification;
