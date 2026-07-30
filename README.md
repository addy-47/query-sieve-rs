# Query Sieve

**High-Performance Neural Query Classifiers for Realtime Voice AI & Durable Memory**

`query-sieve` is a Rust crate providing sub-20ms CPU inference engines for pre-retrieval scope routing and intent filtering across English, Devanagari Hindi, and code-switched Hinglish.

---

## 🚀 Classifiers & Models Included

### 1. `MemoryScopeClassifier` (4-Class Pre-Retrieval Scope Router)

Classifies user queries into 4 pre-retrieval memory scopes using a fine-tuned **ModernBERT INT8 ONNX** model:
- **`ChitChat`** (Label 0): Casual conversation, greetings, humor, identity questions.
- **`User`** (Label 1): Personal facts, user preferences, core profile updates.
- **`Domain`** (Label 2): Code, math, domain tasks, technical inquiries (**Primary Default**).
- **`Temporal`** (Label 3): Time-sensitive queries, schedules, dates, reminders, past session history.

Includes calibrated confidence thresholding ($\tau^* = 0.81$) that safely defaults low-confidence predictions to **`Domain`**, achieving **98.08% Non-Default Label Precision**.

#### Performance & Benchmark Metrics
| Metric | Value | Target / SLA |
|---|---|---|
| **Holdout Test Accuracy** | **96.60%** (2,201 test items) | ≥ 85.0% |
| **Calibrated Accuracy ($\tau^* = 0.81$)** | **91.60%** | ≥ 90.0% |
| **Non-Default Label Precision** | **98.08%** | ≥ 98.0% |
| **Uncertainty Fallback Rate** | **6.00%** | ≤ 10.0% |
| **Rust CPU P50 Latency (Local Desktop)** | **17.84 ms / query** | 10–30 ms |
| **Rust CPU P95 Latency (Local Desktop)** | **27.72 ms / query** | < 40 ms |
| **Rust CPU P99 Latency (Local Desktop)** | **52.27 ms / query** | < 50 ms |
| **INT8 ONNX File Size** | **143.67 MB** | < 150 MB |

#### HuggingFace Repositories
- **Model**: [`addyo07/query-scope-classifier`](https://huggingface.co/addyo07/query-scope-classifier)
- **Dataset**: [`addyo07/query-classification-dataset`](https://huggingface.co/datasets/addyo07/query-classification-dataset) (`v2/memory_scope_golden_v1.json`)

---

### 2. `GenericSemanticClassifier` (2-Class Binary Chit-Chat Filter)

Filters casual chit-chat vs semantic facts:
- **`Generic`**: Greetings, filler, commands, chit-chat (no durable value).
- **`Semantic`**: Facts, preferences, durable details worth storing.

#### Performance & Benchmark Metrics
| Metric | Value |
|---|---|
| **Test Accuracy** | **98.39%** (12,044 test items) |
| **Precision** | **0.9844** |
| **Recall** | **0.9834** |
| **F1 Score** | **0.9839** |
| **Multi-Thread P50 Latency** | **8.39 ms / query** |
| **Single-Thread P50 Latency** | **14.81 ms / query** |

#### HuggingFace Repositories
- **Model**: [`addyo07/distilbert-query-classifier`](https://huggingface.co/addyo07/distilbert-query-classifier)
- **Dataset**: [`addyo07/query-classification-dataset`](https://huggingface.co/datasets/addyo07/query-classification-dataset) (`v1/query_classification_golden_v1.json`)

---

## 💻 Rust Code Usage

```rust
use query_sieve::{MemoryScopeClassifier, MemoryScope, GenericSemanticClassifier, Classification, ClassifierConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ------------------------------------------------------------------------
    // 1. MemoryScopeClassifier (4-Class Router)
    // ------------------------------------------------------------------------
    let scope_classifier = MemoryScopeClassifier::load(
        "~/.vox/models/classifier/modernbert_memory_scope/model_quantized.onnx",
        "~/.vox/models/classifier/modernbert_memory_scope/tokenizer.json",
    )?;

    let scope = scope_classifier.classify("aaj sham ko mera schedule kya hai?")?;
    match scope {
        MemoryScope::ChitChat => println!("Route to ChitChat Handler"),
        MemoryScope::User => println!("Route to User Profile Memory"),
        MemoryScope::Domain => println!("Route to Domain Knowledge Base"),
        MemoryScope::Temporal => println!("Route to Session History / Calendar"),
    }

    // ------------------------------------------------------------------------
    // 2. Custom Configurable Limits
    // ------------------------------------------------------------------------
    let config = ClassifierConfig {
        model_path: "~/.vox/models/classifier/modernbert_memory_scope/model_quantized.onnx".into(),
        tokenizer_path: "~/.vox/models/classifier/modernbert_memory_scope/tokenizer.json".into(),
        max_token_length: Some(32),              // Max tokens passed to ONNX (None = unlimited)
        max_input_chars: Some(512),             // Max input string length (None = unlimited)
        max_words_for_classification: None,     // Word bypass threshold (None = disabled)
        intra_op_threads: 4,
    };
    let custom_classifier = MemoryScopeClassifier::load_with_config(config)?;

    // ------------------------------------------------------------------------
    // 3. GenericSemanticClassifier (2-Class Binary Filter)
    // ------------------------------------------------------------------------
    let generic_classifier = GenericSemanticClassifier::load(
        "~/.vox/models/classifier/distilbert-query-classifier/model_quantized.onnx",
        "~/.vox/models/classifier/distilbert-query-classifier/tokenizer.json",
    )?;

    let result = generic_classifier.classify("my name is John")?;
    if result.is_semantic() {
        println!("Store in memory graph");
    }

    Ok(())
}
```

---

## 🧪 Running Tests

```bash
cargo test
```

Includes dedicated integration test suites:
- `tests/generic_classifier_test.rs`
- `tests/memory_scope_test.rs`

---

## 📜 License

MIT
