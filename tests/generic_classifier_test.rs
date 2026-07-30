use std::path::PathBuf;
use query_sieve::{ClassifierConfig, GenericSemanticClassifier, Classification};

fn model_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".vox/models/classifier/distilbert-query-classifier")
}

#[test]
fn test_generic_classifier_config_limits() {
    let config = ClassifierConfig {
        max_token_length: Some(64),
        max_input_chars: Some(512),
        max_words_for_classification: Some(10),
        ..Default::default()
    };

    assert_eq!(config.max_token_length, Some(64));
    assert_eq!(config.max_input_chars, Some(512));
    assert_eq!(config.max_words_for_classification, Some(10));
}

#[test]
fn test_generic_classifier_word_bypass() {
    let model_path = model_dir().join("model_quantized.onnx");
    let tokenizer_path = model_dir().join("tokenizer.json");

    if !model_path.exists() {
        eprintln!("v1 DistilBERT model not found at {:?}, skipping live inference test", model_path);
        return;
    }

    let classifier = GenericSemanticClassifier::load(&model_path, &tokenizer_path)
        .expect("Failed to load GenericSemanticClassifier");

    let res = classifier.classify("my name is John and I live in San Francisco California").unwrap();
    assert_eq!(res, Classification::Semantic);
}
