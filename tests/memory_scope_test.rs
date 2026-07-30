use std::path::PathBuf;
use query_sieve::{MemoryScopeClassifier, MemoryScope, ClassifierConfig};

fn model_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".vox/models/classifier/modernbert_memory_scope")
}

fn model_path() -> PathBuf {
    model_dir().join("model_quantized.onnx")
}

fn tokenizer_path() -> PathBuf {
    model_dir().join("tokenizer.json")
}

#[test]
fn test_memory_scope_classifier_load_and_classify() {
    let mp = model_path();
    let tp = tokenizer_path();

    assert!(mp.exists(), "MemoryScope ONNX model not found at {:?}", mp);
    assert!(tp.exists(), "MemoryScope tokenizer not found at {:?}", tp);

    let classifier = MemoryScopeClassifier::load(&mp, &tp)
        .expect("Failed to load MemoryScopeClassifier");

    // ChitChat
    let scope_chitchat = classifier.classify("hello how are you today").unwrap();
    assert_eq!(scope_chitchat, MemoryScope::ChitChat);

    // User
    let scope_user = classifier.classify("my favorite food is pizza and I live in Seattle").unwrap();
    assert_eq!(scope_user, MemoryScope::User);

    // Domain
    let scope_domain = classifier.classify("fn calculate_factorial(n: u64) -> u64").unwrap();
    assert_eq!(scope_domain, MemoryScope::Domain);

    println!("MemoryScopeClassifier integration test PASSED cleanly!");
}

#[test]
fn test_memory_scope_unlimited_config() {
    let mp = model_path();
    let tp = tokenizer_path();

    if !mp.exists() {
        return;
    }

    let config = ClassifierConfig {
        model_path: mp.to_string_lossy().to_string(),
        tokenizer_path: tp.to_string_lossy().to_string(),
        max_token_length: None, // Disable token sequence length limit
        max_input_chars: None, // Disable character limit
        max_words_for_classification: None,
        intra_op_threads: 0,
    };

    let classifier = MemoryScopeClassifier::load_with_config(config)
        .expect("Failed to load MemoryScopeClassifier with unlimited config");

    let scope = classifier.classify("pub fn calculate_sum(a: i32, b: i32) -> i32").unwrap();
    assert_eq!(scope, MemoryScope::Domain);
}
