//! Classifier configuration types and optional limits.

pub const DEFAULT_MAX_WORDS_FOR_CLASSIFICATION: usize = 10;
pub const DEFAULT_MAX_INPUT_CHARS: usize = 512;
pub const DEFAULT_GENERIC_MAX_TOKEN_LENGTH: usize = 64;
pub const DEFAULT_MEMORY_SCOPE_MAX_TOKEN_LENGTH: usize = 32;

/// Configuration for query classifiers.
#[derive(Debug, Clone)]
pub struct ClassifierConfig {
    /// Path to the ONNX model file (*.onnx).
    pub model_path: String,
    /// Path to the tokenizer file (tokenizer.json).
    pub tokenizer_path: String,
    /// Maximum token sequence length passed to ONNX tensor input (`Some(N)` to truncate, `None` or `0` for unlimited).
    pub max_token_length: Option<usize>,
    /// Maximum input text length in raw characters (`Some(N)` to enforce, `None` or `0` for unlimited).
    pub max_input_chars: Option<usize>,
    /// Number of intra-op threads for ONNX Runtime (0 = system default).
    pub intra_op_threads: usize,
    /// Maximum word count threshold for bypass (for generic classifier; `None` or `0` to disable bypass).
    pub max_words_for_classification: Option<usize>,
}

impl Default for ClassifierConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            tokenizer_path: String::new(),
            max_token_length: Some(DEFAULT_GENERIC_MAX_TOKEN_LENGTH),
            max_input_chars: Some(DEFAULT_MAX_INPUT_CHARS),
            intra_op_threads: 0,
            max_words_for_classification: Some(DEFAULT_MAX_WORDS_FOR_CLASSIFICATION),
        }
    }
}
