use std::path::PathBuf;
use std::time::Instant;

/// Path to the model directory relative to the crate root.
fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models")
}

fn model_path() -> PathBuf {
    model_dir().join("model_quantized.onnx")
}

fn tokenizer_path() -> PathBuf {
    model_dir().join("tokenizer.json")
}

#[test]
fn test_model_exists() {
    let mp = model_path();
    let tp = tokenizer_path();

    assert!(mp.exists(), "Model file not found: {:?}", mp);
    assert!(tp.exists(), "Tokenizer file not found: {:?}", tp);

    let model_size = std::fs::metadata(&mp).unwrap().len();
    let tokenizer_size = std::fs::metadata(&tp).unwrap().len();

    println!("Model size: {:.1} MB", model_size as f64 / 1_048_576.0);
    println!("Tokenizer size: {:.1} KB", tokenizer_size as f64 / 1024.0);
}

#[test]
fn test_load_classifier() {
    let classifier = query_sieve::GenericSemanticClassifier::load(
        &model_path(),
        &tokenizer_path(),
    );

    assert!(classifier.is_ok(), "Failed to load classifier: {:?}", classifier.err());
    println!("Classifier loaded successfully");
    println!("Output layer: {}", classifier.unwrap().output_name());
}

#[test]
fn test_english_generic_queries() {
    let classifier = load_classifier();

    let generic_queries = vec![
        ("hello", true),
        ("how are you", true),
        ("stop", true),
        ("thanks", true),
        ("okay got it", true),
        ("what time is it", true),
        ("tell me a joke", true),
        ("never mind", true),
        ("yes please continue", true),
        ("good morning", true),
        ("excuse me", true),
        ("go back", true),
        ("that's all", true),
        ("i see", true),
        ("what's up", true),
    ];

    for (query, should_be_generic) in &generic_queries {
        let result = classifier.classify(query);
        assert!(result.is_ok(), "Classification failed for '{}': {:?}", query, result.err());
        let classification = result.unwrap();
        let is_generic = classification.is_generic();
        assert_eq!(
            is_generic, *should_be_generic,
            "'{}' expected GENERIC={} but got {:?}",
            query, should_be_generic, classification
        );
    }

    println!("All {} English GENERIC queries passed!", generic_queries.len());
}

#[test]
fn test_english_semantic_queries() {
    let classifier = load_classifier();

    let semantic_queries = vec![
        ("my name is John", true),
        ("I live in Mumbai", true),
        ("my sister is a doctor", true),
        ("I love spicy food", true),
        ("I am allergic to peanuts", true),
        ("my favorite color is blue", true),
        ("I'm planning to visit Japan next spring", true),
        ("remember I said I'm allergic to peanuts", true),
        ("my father lives in New York", true),
        ("I work as a software engineer", true),
        ("I think dark chocolate is better than milk chocolate", true),
        ("my birthday is on January 5th", true),
        ("I'm going to start learning guitar next month", true),
        ("how long does it take to drive to Bangalore", true),
    ];

    for (query, should_be_semantic) in &semantic_queries {
        let result = classifier.classify(query);
        assert!(result.is_ok(), "Classification failed for '{}': {:?}", query, result.err());
        let classification = result.unwrap();
        assert_eq!(
            classification.is_semantic(), *should_be_semantic,
            "'{}' expected SEMANTIC={} but got {:?}",
            query, should_be_semantic, classification
        );
    }

    println!("All {} English SEMANTIC queries passed!", semantic_queries.len());
}

#[test]
fn test_hindi_generic_queries() {
    let classifier = load_classifier();

    let generic_queries = vec![
        ("नमस्ते", true),
        ("क्या हाल है", true),
        ("रुको", true),
        ("शुक्रिया", true),
        ("ठीक है", true),
        ("अच्छा", true),
        ("बंद करो", true),
        ("माफ़ कीजिए", true),
        ("क्या समय हुआ है", true),
        ("हाँ जी", true),
        ("कोई बात नहीं", true),
        ("चलो ठीक है", true),
        ("आप कैसे हैं", true),
        ("है ना", true),
        ("धन्यवाद", true),
    ];

    for (query, should_be_generic) in &generic_queries {
        let result = classifier.classify(query);
        assert!(result.is_ok(), "Classification failed for '{}': {:?}", query, result.err());
        let classification = result.unwrap();
        assert_eq!(
            classification.is_generic(), *should_be_generic,
            "'{}' expected GENERIC={} but got {:?}",
            query, should_be_generic, classification
        );
    }

    println!("All {} Hindi GENERIC queries passed!", generic_queries.len());
}

#[test]
fn test_hindi_semantic_queries() {
    let classifier = load_classifier();

    let semantic_queries = vec![
        ("मेरा नाम रवि है", true),
        ("मैं दिल्ली में रहता हूँ", true),
        ("मेरी बहन डॉक्टर है", true),
        ("मुझे मसालेदार खाना पसंद है", true),
        ("मुझे मूँगफली से एलर्जी है", true),
        ("मेरे पिता मुंबई में रहते हैं", true),
        ("मेरा पसंदीदा रंग नीला है", true),
        ("मैं अगले महीने गिटार सीखना शुरू करूँगा", true),
        ("याद है मैंने कहा था मुझे एलर्जी है", true),
        ("मैं एक सॉफ्टवेयर इंजीनियर हूँ", true),
        ("मेरा जन्मदिन 5 जनवरी को है", true),
    ];

    for (query, should_be_semantic) in &semantic_queries {
        let result = classifier.classify(query);
        assert!(result.is_ok(), "Classification failed for '{}': {:?}", query, result.err());
        let classification = result.unwrap();
        assert_eq!(
            classification.is_semantic(), *should_be_semantic,
            "'{}' expected SEMANTIC={} but got {:?}",
            query, should_be_semantic, classification
        );
    }

    println!("All {} Hindi SEMANTIC queries passed!", semantic_queries.len());
}

#[test]
fn test_long_sentence_bypass() {
    // Sentences >10 words should bypass the model entirely and return SEMANTIC.
    let classifier = load_classifier();

    let long_queries = vec![
        "I went to the store yesterday and bought some milk and eggs for breakfast",
        "my name is John and I live in Mumbai with my wife and two children",
        "I remember you told me that the meeting was scheduled for next Tuesday afternoon",
        "I think the blue car is better than the red one because it has more features",
        "कल मैं बाजार गया था और वहाँ से मैंने दूध और अंडे खरीदे नाश्ते के लिए",
    ];

    for query in &long_queries {
        let word_count = query.split_whitespace().count();
        assert!(
            word_count > 10,
            "Test query must have >10 words: '{}' ({} words)",
            query, word_count
        );

        let result = classifier.classify(query);
        assert!(result.is_ok(), "Classification failed for '{}': {:?}", query, result.err());
        let classification = result.unwrap();
        assert!(
            classification.is_semantic(),
            "Long sentence '{}' ({} words) should bypass to SEMANTIC but got {:?}",
            query, word_count, classification
        );
    }

    println!("All {} long-sentence bypass tests passed!", long_queries.len());
}

#[test]
fn test_short_sentence_bypass_disabled() {
    // When max_words_for_classification = 0, the bypass is disabled
    // and all sentences go through the model.
    let config = query_sieve::ClassifierConfig {
        model_path: model_path().to_string_lossy().to_string(),
        tokenizer_path: tokenizer_path().to_string_lossy().to_string(),
        max_words_for_classification: 0, // disable bypass
        ..Default::default()
    };

    let classifier = query_sieve::GenericSemanticClassifier::load_with_config(config)
        .expect("Failed to load classifier with custom config");

    let long_query = "I went to the store yesterday and bought some milk and eggs for breakfast";
    let result = classifier.classify(long_query);
    assert!(result.is_ok(), "Classification failed: {:?}", result.err());
    let classification = result.unwrap();
    // Even long queries go through the model; this should still be SEMANTIC
    assert!(classification.is_semantic(), "Expected SEMANTIC but got {:?}", classification);
    println!("Short-sentence bypass disabled: long query correctly classified as {:?}", classification);
}

#[test]
fn test_latency_benchmark() {
    let classifier = load_classifier();

    let test_queries = vec![
        "hello",
        "my name is John",
        "stop talking please",
        "नमस्ते क्या हाल है",
        "मेरा नाम रवि है",
        "what is the capital of France",
        "thanks for your help",
        "good morning how can I help you",
        // Short queries only — long queries bypass the model
    ];

    let n_runs = 500;
    let mut latencies_ms = Vec::with_capacity(n_runs);

    // Warmup
    for _ in 0..20 {
        let _ = classifier.classify("warmup test");
    }

    for i in 0..n_runs {
        let query = test_queries[i % test_queries.len()];
        let start = Instant::now();
        let _ = classifier.classify(query).unwrap();
        let elapsed = start.elapsed();
        latencies_ms.push(elapsed.as_secs_f64() * 1000.0);
    }

    latencies_ms.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());

    let mean = latencies_ms.iter().sum::<f64>() / n_runs as f64;
    let p50 = latencies_ms[n_runs / 2];
    let p95 = latencies_ms[(n_runs as f64 * 0.95) as usize];
    let p99 = latencies_ms[(n_runs as f64 * 0.99) as usize];
    let min = latencies_ms[0];
    let max = latencies_ms[n_runs - 1];

    println!("\n=== CPU Latency Benchmark ({n_runs} runs) ===");
    println!("  Mean: {mean:.2} ms");
    println!("  P50:  {p50:.2} ms");
    println!("  P95:  {p95:.2} ms");
    println!("  P99:  {p99:.2} ms");
    println!("  Min:  {min:.2} ms");
    println!("  Max:  {max:.2} ms");

    assert!(
        p99 < 50.0,
        "P99 latency ({p99:.2}ms) exceeds 50ms target!"
    );
    println!("\n  ✅ PASS: P99 latency ({p99:.2}ms) < 50ms target!");
}

#[test]
fn test_single_thread_latency_benchmark() {
    use query_sieve::ClassifierConfig;

    let config = ClassifierConfig {
        model_path: model_path().to_string_lossy().to_string(),
        tokenizer_path: tokenizer_path().to_string_lossy().to_string(),
        intra_op_threads: 1,  // single-thread CPU
        ..Default::default()
    };

    let classifier = query_sieve::GenericSemanticClassifier::load_with_config(config)
        .expect("Failed to load classifier for single-thread benchmark");

    let test_queries = vec![
        "hello",
        "my name is John",
        "stop talking please",
        "नमस्ते क्या हाल है",
        "मेरा नाम रवि है",
        "what is the capital of France",
        "thanks for your help",
    ];

    let n_runs = 200;
    let mut latencies_ms = Vec::with_capacity(n_runs);

    // Warmup
    for _ in 0..10 {
        let _ = classifier.classify("warmup test");
    }

    for i in 0..n_runs {
        let query = test_queries[i % test_queries.len()];
        let start = Instant::now();
        let _ = classifier.classify(query).unwrap();
        let elapsed = start.elapsed();
        latencies_ms.push(elapsed.as_secs_f64() * 1000.0);
    }

    latencies_ms.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());

    let mean = latencies_ms.iter().sum::<f64>() / n_runs as f64;
    let p50 = latencies_ms[n_runs / 2];
    let p95 = latencies_ms[(n_runs as f64 * 0.95) as usize];
    let p99 = latencies_ms[(n_runs as f64 * 0.99) as usize];
    let min = latencies_ms[0];
    let max = latencies_ms[n_runs - 1];

    println!("\n=== Single-Thread CPU Latency Benchmark ({n_runs} runs, intra_op_threads=1) ===");
    println!("  Mean: {mean:.2} ms");
    println!("  P50:  {p50:.2} ms");
    println!("  P95:  {p95:.2} ms");
    println!("  P99:  {p99:.2} ms");
    println!("  Min:  {min:.2} ms");
    println!("  Max:  {max:.2} ms");

    assert!(
        p99 < 50.0,
        "P99 single-thread latency ({p99:.2}ms) exceeds 50ms target!"
    );
    println!("\n  ✅ PASS: P99 single-thread latency ({p99:.2}ms) < 50ms target!");
}

/// Helper to load the classifier once and cache it.
fn load_classifier() -> query_sieve::GenericSemanticClassifier {
    query_sieve::GenericSemanticClassifier::load(&model_path(), &tokenizer_path())
        .expect("Failed to load classifier for tests")
}
