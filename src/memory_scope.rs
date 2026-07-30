//! 4-class MemoryScope classification engine (ModernBERT INT8 ONNX).

use std::path::Path;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::config::{ClassifierConfig, DEFAULT_MEMORY_SCOPE_MAX_TOKEN_LENGTH};
use crate::error::ClassifierError;

/// 4-Class Memory Scope Taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryScope {
    /// ChitChat (Label 0): Casual greetings, small talk, identity questions.
    ChitChat = 0,
    /// User (Label 1): Personal facts, user preferences, core profile updates.
    User = 1,
    /// Domain (Label 2): Code, math, domain tasks (PRIMARY DEFAULT).
    Domain = 2,
    /// Temporal (Label 3): Time-sensitive queries, schedules, dates, reminders.
    Temporal = 3,
}

impl MemoryScope {
    /// Return string representation.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ChitChat => "ChitChat",
            Self::User => "User",
            Self::Domain => "Domain",
            Self::Temporal => "Temporal",
        }
    }

    /// Parse integer index to MemoryScope.
    pub fn from_id(id: usize) -> Self {
        match id {
            0 => Self::ChitChat,
            1 => Self::User,
            2 => Self::Domain,
            3 => Self::Temporal,
            _ => Self::Domain,
        }
    }
}

/// Multilingual 4-Class MemoryScope Classifier (ModernBERT INT8 ONNX Engine).
pub struct MemoryScopeClassifier {
    session: std::sync::Mutex<Session>,
    tokenizer: Tokenizer,
    config: ClassifierConfig,
    output_name: String,
    calibrated_tau: f32,
}

impl std::fmt::Debug for MemoryScopeClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryScopeClassifier")
            .field("config", &self.config)
            .field("output_name", &self.output_name)
            .field("calibrated_tau", &self.calibrated_tau)
            .finish()
    }
}

impl MemoryScopeClassifier {
    /// Load MemoryScopeClassifier with default settings (max_token_length = Some(32), no word bypass).
    pub fn load(model_path: impl AsRef<Path>, tokenizer_path: impl AsRef<Path>) -> Result<Self, ClassifierError> {
        let config = ClassifierConfig {
            model_path: model_path.as_ref().to_string_lossy().to_string(),
            tokenizer_path: tokenizer_path.as_ref().to_string_lossy().to_string(),
            max_token_length: Some(DEFAULT_MEMORY_SCOPE_MAX_TOKEN_LENGTH),
            max_words_for_classification: None,
            ..Default::default()
        };
        Self::load_with_config(config)
    }

    /// Load MemoryScopeClassifier with custom configuration.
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

        let mut session = builder
            .commit_from_file(&config.model_path)
            .map_err(|e| ClassifierError::LoadFailed(format!(
                "Failed to load MemoryScope model from '{}': {e}", config.model_path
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

        // Warmup pass
        {
            let warmup_ids = vec![101i64; 16];
            let warmup_mask = vec![1i64; 16];
            if let (Ok(id_t), Ok(mask_t)) = (
                Tensor::from_array((vec![1usize, 16], warmup_ids.into_boxed_slice())),
                Tensor::from_array((vec![1usize, 16], warmup_mask.into_boxed_slice()))
            ) {
                let _ = session.run(ort::inputs![
                    "input_ids" => id_t,
                    "attention_mask" => mask_t
                ]);
            }
        }

        Ok(Self {
            session: std::sync::Mutex::new(session),
            tokenizer,
            config,
            output_name,
            calibrated_tau: 0.81f32,
        })
    }

    /// Classify query text into 4-class MemoryScope using calibrated threshold tau* = 0.81 fallback.
    pub fn classify(&self, text: &str) -> Result<MemoryScope, ClassifierError> {
        let (scope, _, _) = self.classify_raw(text)?;
        Ok(scope)
    }

    /// Classify query text returning Scope, max confidence probability, and raw logits.
    pub fn classify_raw(&self, text: &str) -> Result<(MemoryScope, f32, Vec<f32>), ClassifierError> {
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

        let encoding = self.tokenizer
            .encode(trimmed, true)
            .map_err(|e| ClassifierError::TokenizationFailed(e.to_string()))?;

        let input_ids = encoding.get_ids();
        let attention_mask = encoding.get_attention_mask();

        let seq_len = match self.config.max_token_length {
            Some(max_len) if max_len > 0 => input_ids.len().min(max_len),
            _ => input_ids.len(),
        };

        let ids_vec: Vec<i64> = input_ids[..seq_len].iter().map(|&x| x as i64).collect();
        let mask_vec: Vec<i64> = attention_mask[..seq_len].iter().map(|&x| x as i64).collect();

        let input_ids_tensor = Tensor::from_array((
            vec![1usize, seq_len],
            ids_vec.into_boxed_slice(),
        ))
            .map_err(|e| ClassifierError::InferenceFailed(format!("Input_ids tensor: {e}")))?;

        let attention_mask_tensor = Tensor::from_array((
            vec![1usize, seq_len],
            mask_vec.into_boxed_slice(),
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
        if logits_data.len() < 4 {
            return Err(ClassifierError::InferenceFailed(format!(
                "Expected 4 logits for MemoryScope, got {}", logits_data.len()
            )));
        }

        // Softmax
        let max_logit = logits_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits_data.iter().map(|&x| (x - max_logit).exp()).collect();
        let sum_exp: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&x| x / sum_exp).collect();

        let mut max_p = f32::NEG_INFINITY;
        let mut raw_pred_id = 0;
        for (i, &p) in probs.iter().enumerate() {
            if p > max_p {
                max_p = p;
                raw_pred_id = i;
            }
        }

        let domain_id = MemoryScope::Domain as usize;
        let final_scope_id = if raw_pred_id != domain_id && max_p < self.calibrated_tau {
            domain_id
        } else {
            raw_pred_id
        };

        Ok((MemoryScope::from_id(final_scope_id), max_p, logits_data))
    }

    pub fn output_name(&self) -> &str {
        &self.output_name
    }

    pub fn config(&self) -> &ClassifierConfig {
        &self.config
    }
}
