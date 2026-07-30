//! Generic vs Semantic 2-class binary query classifier engine.

use std::path::Path;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::config::ClassifierConfig;
use crate::error::ClassifierError;

/// Classification result for a single query.
#[derive(Debug, Clone, PartialEq, Eq)]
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

/// Binary classifier for Generic vs Semantic queries.
pub struct GenericSemanticClassifier {
    session: std::sync::Mutex<Session>,
    tokenizer: Tokenizer,
    config: ClassifierConfig,
    output_name: String,
}

impl std::fmt::Debug for GenericSemanticClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenericSemanticClassifier")
            .field("config", &self.config)
            .field("output_name", &self.output_name)
            .finish()
    }
}

impl GenericSemanticClassifier {
    /// Load the classifier from model and tokenizer paths using default settings.
    pub fn load(model_path: impl AsRef<Path>, tokenizer_path: impl AsRef<Path>) -> Result<Self, ClassifierError> {
        let config = ClassifierConfig {
            model_path: model_path.as_ref().to_string_lossy().to_string(),
            tokenizer_path: tokenizer_path.as_ref().to_string_lossy().to_string(),
            ..Default::default()
        };
        Self::load_with_config(config)
    }

    /// Load the classifier with custom configuration.
    pub fn load_with_config(config: ClassifierConfig) -> Result<Self, ClassifierError> {
        let _ = ort::init();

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

        let output_name = session.outputs()
            .first()
            .ok_or_else(|| ClassifierError::LoadFailed("Model has no outputs".into()))?
            .name()
            .to_string();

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

    /// Classify a single text query into Generic or Semantic.
    pub fn classify(&self, text: &str) -> Result<Classification, ClassifierError> {
        let (classification, _) = self.classify_raw(text)?;
        Ok(classification)
    }

    /// Classify and return both classification and raw logits.
    pub fn classify_raw(&self, text: &str) -> Result<(Classification, Vec<f32>), ClassifierError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(ClassifierError::EmptyInput);
        }

        if let Some(max_chars) = self.config.max_input_chars {
            if max_chars > 0 && trimmed.len() > max_chars {
                return Err(ClassifierError::InputTooLong {
                    length: trimmed.len(),
                    max: max_chars,
                });
            }
        }

        // Word count bypass
        if let Some(max_words) = self.config.max_words_for_classification {
            if max_words > 0 {
                let word_count = trimmed.split_whitespace().count();
                if word_count > max_words {
                    return Ok((Classification::Semantic, vec![-10.0f32, 10.0f32]));
                }
            }
        }

        let encoding = self.tokenizer
            .encode(trimmed, true)
            .map_err(|e| ClassifierError::TokenizationFailed(e.to_string()))?;

        let input_ids = encoding.get_ids();
        let attention_mask = encoding.get_attention_mask();

        let seq_len = match self.config.max_token_length {
            Some(max_len) if max_len > 0 => input_ids.len().min(max_len),
            _ => input_ids.len(),
        };

        let max_len = self.config.max_token_length.unwrap_or(seq_len).max(seq_len);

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

        if seq_len == 0 {
            input_ids_vec[0] = 101i64;
            attention_mask_vec[0] = 1i64;
        }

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

        let mut session = self.session.lock()
            .map_err(|e| ClassifierError::InferenceFailed(format!("Session lock: {e}")))?;

        let outputs = session.run(
            ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
            ]
        )
            .map_err(|e| ClassifierError::InferenceFailed(format!("ONNX inference: {e}")))?;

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

        let classification = if logits_data[1] > logits_data[0] {
            Classification::Semantic
        } else {
            Classification::Generic
        };

        Ok((classification, logits_data))
    }

    pub fn output_name(&self) -> &str {
        &self.output_name
    }

    pub fn config(&self) -> &ClassifierConfig {
        &self.config
    }
}
