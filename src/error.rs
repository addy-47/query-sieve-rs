use std::fmt;

/// Errors that can occur during classification.
#[derive(Debug)]
pub enum ClassifierError {
    /// Failed to load the ONNX model or tokenizer.
    LoadFailed(String),
    /// Tokenization of input text failed.
    TokenizationFailed(String),
    /// ONNX Runtime inference failed.
    InferenceFailed(String),
    /// Input text is empty after trimming.
    EmptyInput,
    /// Input text exceeds maximum allowed length.
    InputTooLong { length: usize, max: usize },
}

impl fmt::Display for ClassifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LoadFailed(msg) => write!(f, "Failed to load classifier model: {msg}"),
            Self::TokenizationFailed(msg) => write!(f, "Tokenization failed: {msg}"),
            Self::InferenceFailed(msg) => write!(f, "ONNX inference failed: {msg}"),
            Self::EmptyInput => write!(f, "Input text is empty"),
            Self::InputTooLong { length, max } => {
                write!(f, "Input too long: {length} chars (max {max})")
            }
        }
    }
}

impl std::error::Error for ClassifierError {}

impl From<ort::Error> for ClassifierError {
    fn from(e: ort::Error) -> Self {
        Self::InferenceFailed(e.to_string())
    }
}
