use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::ClassifierError;

/// Maximum word count for classification. Sentences longer than this bypass
/// the model entirely and are treated as SEMANTIC. This is because:
/// 1) Long sentences are almost always semantic (contain facts/details).
/// 2) Long sentences are slow to tokenize/infer (<50ms target on CPU).
pub const DEFAULT_MAX_WORDS_FOR_CLASSIFICATION: usize = 10;

/// Classification result for a single query.
#[derive(Debug, Clone, PartialEq)]
pub enum Classification {
    /// Generic query — no durable knowledge value (greetings, commands, chit-chat, fillers).
    Generic,
    /// Semantic query — contains facts, preferences, relationships, or meaningful information.
    Semantic,
}

impl Classification {
    /// Returns `true` if this is a Semantic classification.
    pub fn is_semantic(&self) -> bool {
        matches!(self, Self::Semantic)
    }

    /// Returns `true` if this is a Generic classification.
    pub fn is_generic(&self) -> bool {
        matches!(self, Self::Generic)
    }

    /// Returns the string representation.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Generic => "GENERIC",
            Self::Semantic => "SEMANTIC",
        }
    }
}

/// Configuration for the classifier.
#[derive(Debug, Clone)]
pub struct ClassifierConfig {
    /// Path to the ONNX model file (*.onnx).
    pub model_path: String,
    /// Path to the tokenizer file (tokenizer.json).
    pub tokenizer_path: String,
    /// Maximum sequence length (in tokens). Default: 64.
    pub max_length: usize,
    /// Maximum input text length (in characters). Default: 512.
    pub max_input_chars: usize,
    /// Number of intra-op threads for ONNX Runtime (0 = default). Default: 0.
    pub intra_op_threads: usize,
    /// Maximum word count for model classification. If the input has more words
    /// than this, the classifier bypasses the model and returns SEMANTIC.
    /// Set to 0 to disable the bypass. Default: 10.
    pub max_words_for_classification: usize,
}

impl Default for ClassifierConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            tokenizer_path: String::new(),
            max_length: 64,
            max_input_chars: 512,
            intra_op_threads: 0,
            max_words_for_classification: DEFAULT_MAX_WORDS_FOR_CLASSIFICATION,
        }
    }
}

/// Binary classifier for Generic vs Semantic queries.
///
/// Thread-safe: after construction, the session and tokenizer are read-only.
/// However, `ort::session::Session::run()` takes `&mut self`,
/// so this struct uses interior mutability via a `std::sync::Mutex`.
pub struct GenericSemanticClassifier {
    session: std::sync::Mutex<Session>,
    tokenizer: Tokenizer,
    config: ClassifierConfig,
    output_name: String,
}

// Manual Debug impl because `Session` may not implement `Debug`.
impl std::fmt::Debug for GenericSemanticClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenericSemanticClassifier")
            .field("config", &self.config)
            .field("output_name", &self.output_name)
            .finish()
    }
}

impl GenericSemanticClassifier {
    /// Load the classifier from model and tokenizer paths.
    /// Uses default configuration (max_length=64, no threading override).
    pub fn load(model_path: impl AsRef<Path>, tokenizer_path: impl AsRef<Path>) -> Result<Self, ClassifierError> {
        let config = ClassifierConfig {
            model_path: model_path.as_ref().to_string_lossy().to_string(),
            tokenizer_path: tokenizer_path.as_ref().to_string_lossy().to_string(),
            ..Default::default()
        };
        Self::load_with_config(config)
    }

    /// Load the classifier with a custom configuration.
    pub fn load_with_config(config: ClassifierConfig) -> Result<Self, ClassifierError> {
        // Initialize ort (idempotent if already initialized)
        let _ = ort::init();

        // Build ONNX Runtime session
        let mut builder = Session::builder()
            .map_err(|e| ClassifierError::LoadFailed(e.to_string()))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| ClassifierError::LoadFailed(e.to_string()))?;

        if config.intra_op_threads > 0 {
            builder = builder
                .with_intra_threads(config.intra_op_threads)
                .map_err(|e| ClassifierError::LoadFailed(e.to_string()))?;
        }

        let session = builder
            .commit_from_file(&config.model_path)
            .map_err(|e| ClassifierError::LoadFailed(format!(
                "Failed to load model from '{}': {e}", config.model_path
            )))?;

        // Determine the first output name
        let output_name = session.outputs()
            .first()
            .ok_or_else(|| ClassifierError::LoadFailed("Model has no outputs".into()))?
            .name()
            .to_string();

        // Load tokenizer
        let tokenizer = Tokenizer::from_file(&config.tokenizer_path)
            .map_err(|e| ClassifierError::LoadFailed(format!(
                "Failed to load tokenizer from '{}': {e}", config.tokenizer_path
            )))?;

        Ok(Self {
            session: std::sync::Mutex::new(session),
            tokenizer,
            config,
            output_name,
        })
    }

    /// Classify a single text query.
    /// Returns `Classification::Generic` or `Classification::Semantic`.
    pub fn classify(&self, text: &str) -> Result<Classification, ClassifierError> {
        let (classification, _) = self.classify_raw(text)?;
        Ok(classification)
    }

    /// Classify and return both the classification and raw logits (for diagnostics).
    pub fn classify_raw(&self, text: &str) -> Result<(Classification, Vec<f32>), ClassifierError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(ClassifierError::EmptyInput);
        }
        if trimmed.len() > self.config.max_input_chars {
            return Err(ClassifierError::InputTooLong {
                length: trimmed.len(),
                max: self.config.max_input_chars,
            });
        }

        // Bypass: if the input has more words than the threshold, treat as SEMANTIC
        // without running the model. Long sentences are almost always semantic and
        // skipping inference saves latency for the <50ms CPU target.
        let word_count = trimmed.split_whitespace().count();
        if self.config.max_words_for_classification > 0
            && word_count > self.config.max_words_for_classification
        {
            // Return SEMANTIC with placeholder logits [low, high]
            return Ok((Classification::Semantic, vec![-10.0f32, 10.0f32]));
        }

        // Tokenize
        let encoding = self.tokenizer
            .encode(trimmed, true)
            .map_err(|e| ClassifierError::TokenizationFailed(e.to_string()))?;

        let input_ids = encoding.get_ids();
        let attention_mask = encoding.get_attention_mask();
        let max_len = self.config.max_length;
        let seq_len = input_ids.len().min(max_len);

        // Build padded input_ids and attention_mask
        let mut input_ids_vec = vec![0i64; max_len];
        let mut attention_mask_vec = vec![0i64; max_len];

        for i in 0..seq_len {
            input_ids_vec[i] = input_ids[i] as i64;
            attention_mask_vec[i] = if i < attention_mask.len() {
                attention_mask[i] as i64
            } else {
                1i64
            };
        }

        // Fallback: if empty encoding, use [CLS] token (id 101 for BERT-based models)
        if seq_len == 0 {
            input_ids_vec[0] = 101i64;
            attention_mask_vec[0] = 1i64;
        }

        // Create input tensors
        let input_ids_tensor = Tensor::from_array((
            vec![1usize, max_len],
            input_ids_vec.into_boxed_slice(),
        ))
            .map_err(|e| ClassifierError::InferenceFailed(format!("Input_ids tensor: {e}")))?;

        let attention_mask_tensor = Tensor::from_array((
            vec![1usize, max_len],
            attention_mask_vec.into_boxed_slice(),
        ))
            .map_err(|e| ClassifierError::InferenceFailed(format!("Attention mask tensor: {e}")))?;

        // Run inference (requires mutable session)
        let mut session = self.session.lock()
            .map_err(|e| ClassifierError::InferenceFailed(format!("Session lock: {e}")))?;

        let outputs = session.run(
            ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
            ]
        )
            .map_err(|e| ClassifierError::InferenceFailed(format!("ONNX inference: {e}")))?;

        // Extract logits from the output
        let output_value = outputs
            .get(&self.output_name)
            .ok_or_else(|| ClassifierError::InferenceFailed(format!(
                "Output '{}' not found in model results", self.output_name
            )))?;

        let logits = output_value
            .try_extract_array::<f32>()
            .map_err(|e| ClassifierError::InferenceFailed(format!(
                "Failed to extract output array: {e}"
            )))?;

        let logits_data: Vec<f32> = logits.iter().copied().collect();

        if logits_data.len() < 2 {
            return Err(ClassifierError::InferenceFailed(format!(
                "Expected >=2 logits, got {}", logits_data.len()
            )));
        }

        // Argmax: index 0 = GENERIC, index 1 = SEMANTIC
        let classification = if logits_data[1] > logits_data[0] {
            Classification::Semantic
        } else {
            Classification::Generic
        };

        Ok((classification, logits_data))
    }

    /// Return the output name for diagnostics.
    pub fn output_name(&self) -> &str {
        &self.output_name
    }

    /// Return the current config.
    pub fn config(&self) -> &ClassifierConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classification_variants() {
        assert!(Classification::Generic.is_generic());
        assert!(!Classification::Generic.is_semantic());
        assert!(Classification::Semantic.is_semantic());
        assert!(!Classification::Semantic.is_generic());
        assert_eq!(Classification::Generic.as_str(), "GENERIC");
        assert_eq!(Classification::Semantic.as_str(), "SEMANTIC");
    }

    #[test]
    fn test_classifier_config_defaults() {
        let config = ClassifierConfig::default();
        assert_eq!(config.max_length, 64);
        assert_eq!(config.max_input_chars, 512);
    }

    #[test]
    fn test_empty_input_error() {
        let err = ClassifierError::EmptyInput;
        assert_eq!(err.to_string(), "Input text is empty");
    }

    #[test]
    fn test_input_too_long_error() {
        let err = ClassifierError::InputTooLong { length: 600, max: 512 };
        assert!(err.to_string().contains("600"));
        assert!(err.to_string().contains("512"));
    }

    #[test]
    fn test_classify_without_model() {
        let err = GenericSemanticClassifier::load(
            "/nonexistent/model.onnx",
            "/nonexistent/tokenizer.json",
        ).unwrap_err();
        assert!(err.to_string().contains("Failed to load"), "Error: {err}");
    }
}
